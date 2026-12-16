#pragma once
// health.h — the status half of the /health reply.
//
// A server that can no longer answer says so: 503, "status": "failed" and an
// "error" naming the cause. The counters stay. Otherwise 200 and "status": "ok".
// Unit test: tests/unit/test_health.cpp

#include <optional>
#include <string>

#include "httplib.h"
#include "nlohmann/json.hpp"

namespace qinf::server {

inline void set_health_reply(httplib::Response& res, nlohmann::json fields,
                             const std::optional<std::string>& failure) {
    fields["status"] = failure ? "failed" : "ok";
    if (failure) {
        fields["error"] = *failure;
        res.status = 503;
    }
    // A cause can quote bytes that are not UTF-8; the health check must not throw.
    res.set_content(fields.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace),
                    "application/json");
}

}  // namespace qinf::server
