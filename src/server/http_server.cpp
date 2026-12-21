// http_server.cpp
// Minimal HTTP server for Qwen inference with OpenAI-compatible API
//
// main(): options, load, wire, run. The model adapter is engine_adapter.h,
// the endpoints routes.h.
//
// Build dependencies:
//   - cpp-httplib (header-only): https://github.com/yhirose/cpp-httplib
//   - nlohmann/json (header-only): https://github.com/nlohmann/json
//
// Usage:
//   ./qwenium-server [--port 8080] [--model path/to/model.gguf]
//
// The FILE keeps the generic name; the BINARY does not. A process list is
// shared with every other program on the machine, so `http_server` there named
// nothing — `qwenium-server` says whose server it is (src/server/CMakeLists.txt).

#include "inference_server.h"
#include "engine_adapter.h"
#include "routes.h"
#include "server_options.h"
#include "embedding_service.h"

#include "httplib.h"

#include <atomic>
#include <csignal>
#include <fstream>
#include <iostream>
#include <thread>

// Global for signal handling. The watcher thread in main() polls this and does
// the actual shutdown (inference.stop() then http.stop()).
std::atomic<bool> g_shutdown_requested{false};
// Which signal arrived, for the watcher to report. sig_atomic_t because a
// signal handler may only touch a lock-free atomic or a volatile sig_atomic_t.
volatile std::sig_atomic_t g_shutdown_signal = 0;
static_assert(std::atomic<bool>::is_always_lock_free,
              "g_shutdown_requested is written from a signal handler and must be lock-free");

// ASYNC-SIGNAL-SAFE ONLY. This used to print the signal number here, and that
// was a latent hang: std::cout's operator<< allocates and takes the stream
// lock, so a SIGTERM landing while any thread was mid-log would deadlock the
// handler against the lock its own interrupted thread already held — and a
// handler that never returns is a process that ignores SIGTERM forever and
// needs SIGKILL. Set the flags and nothing else; the watcher thread is an
// ordinary thread and may print freely.
void signal_handler(int signal) {
    g_shutdown_signal    = signal;
    g_shutdown_requested = true;
}

// =============================================================================
// Main
// =============================================================================
int main(int argc, char* argv[]) {
    // Quiet ggml's INFO/WARN chatter (e.g. the gallocr "cannot reallocate
    // multi buffer graph" / sched "reserving" lines emitted on every image
    // prefill); forward only errors. Same mechanism as the CLI (cli/main.cpp).
    ggml_log_set([](ggml_log_level level, const char* text, void* user_data) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fprintf(stderr, "%s", text);
        }
        (void)user_data;
    }, nullptr);

    // The flag table and every check that needs no model: server_options.h.
    const qinf::server::OptionsResult parsed = qinf::server::parse_server_options(argc, argv);
    if (parsed.help) {
        std::cout << qinf::server::server_usage(argv[0]);
        return 0;
    }
    if (!parsed.error.empty()) {
        std::cerr << parsed.error << std::endl;
        return 1;
    }
    const qinf::server::ServerOptions& opt = parsed.options;
    // Checked before the load: a bad trace path fails in a second, not after it.
    if (!opt.request_trace_path.empty()) {
        std::ofstream probe(opt.request_trace_path, std::ios::app);
        if (!probe) {
            std::cerr << "Fatal error: --request-trace: expected an appendable file, "
                         "actual '" << opt.request_trace_path << "' cannot be opened"
                      << std::endl;
            return 1;
        }
        std::cout << "Request trace ON (--request-trace " << opt.request_trace_path
                  << "): one JSON line per finished request, counts and prefix "
                     "hashes only." << std::endl;
    }

    // Setup signal handling
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    if (opt.embed) {
        try {
            // --mmproj with --embed loads an embedding model's image tower
            // (gemma4v): /v1/embeddings then also takes image_url items.
            httplib::Server http;  // bound before the load, as in the main path
            if (!qinf::server::bind_or_report(http, opt.listen_on, opt.port)) return 1;
            qinf::server::EmbeddingService service(opt.model_path, static_cast<uint32_t>(opt.max_ctx),
                                                   opt.flash_attn, opt.mmproj_path);
            setup_embedding_routes(http, service);
            std::thread shutdown_thread([&http]() {
                while (!g_shutdown_requested)
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                std::cout << "\nShutdown requested (signal "
                          << static_cast<int>(g_shutdown_signal) << "), stopping server..."
                          << std::endl;
                http.stop();
            });
            std::cout << "Embedding server (" << service.model_id() << ", dim "
                      << service.dim() << ", up to " << service.max_tokens()
                      << " tokens per input"
                      << (service.serves_images() ? ", images: yes (image_url items)" : ", text only")
                      << ") on http://" << opt.listen_on << ":" << opt.port << std::endl;
            std::cout << "Endpoints:\n  GET  /health\n  POST /v1/embeddings\n  GET  /v1/models"
                      << std::endl;
            http.listen_after_bind();
            g_shutdown_requested = true;
            if (shutdown_thread.joinable()) shutdown_thread.join();
            std::cout << "Server stopped" << std::endl;
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "Fatal error: " << e.what() << std::endl;
            return 1;
        }
    }

    try {
        // Bound first, so a busy port fails before a long model load. Declared
        // before the inference server, so it outlives every route it serves.
        httplib::Server http;
        if (!qinf::server::bind_or_report(http, opt.listen_on, opt.port)) return 1;

        const std::unique_ptr<QweniumServerIntegration> loaded = load_integration(opt);
        if (!loaded) return 1;
        QweniumServerIntegration& integration = *loaded;

        const qinf::InferenceServer::Config config = make_server_config(opt, integration);

        qinf::InferenceServer inference(config);
        integration.configure_server(inference);

        // Start inference thread
        std::thread inference_thread([&inference]() {
            inference.run();
        });

        // Setup HTTP server
        qinf::server::setup_routes(http, inference, integration);

        // Shutdown handler thread
        std::thread shutdown_thread([&http, &inference]() {
            while (!g_shutdown_requested) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            std::cout << "\nShutdown requested (signal "
                      << static_cast<int>(g_shutdown_signal) << "), stopping server..."
                      << std::endl;
            inference.stop();
            http.stop();
        });

        std::cout << "Server starting on http://" << opt.listen_on << ":" << opt.port << std::endl;
        std::cout << "Endpoints:" << std::endl;
        std::cout << "  GET  /health" << std::endl;
        std::cout << "  POST /v1/completions       (text-only)" << std::endl;
        std::cout << "  POST /v1/chat/completions"
                  << (integration.vision_enabled()
                          ? "  (text + image_url image input)"
                          : "  (text-only; start with --mmproj for images)")
                  << std::endl;
        std::cout << "  GET  /v1/models" << std::endl;
        std::cout << "Press Ctrl+C to stop" << std::endl;

        http.listen_after_bind();

        // Cleanup. Release the watcher too: listen can also end without a signal.
        g_shutdown_requested = true;
        inference.stop();
        if (inference_thread.joinable()) {
            inference_thread.join();
        }
        if (shutdown_thread.joinable()) {
            shutdown_thread.join();
        }

        std::cout << "Server stopped" << std::endl;
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return 1;
    }
}