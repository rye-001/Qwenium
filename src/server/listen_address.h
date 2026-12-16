// listen_address.h: where the HTTP server listens (--host), and whether another
// server already answers there.
#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdint>
#include <string>

namespace qinf::server {

inline constexpr const char* kAllInterfaces = "0.0.0.0";

// The IPv4 address to bind for a --host value, or "" when it is not one.
// "localhost" means 127.0.0.1: resolving it could pick ::1, which a client on
// 127.0.0.1 does not reach. Other names are refused, not looked up.
inline std::string listen_address(const std::string& host) {
    if (host == "localhost") return "127.0.0.1";
    in_addr a{};
    return inet_pton(AF_INET, host.c_str(), &a) == 1 ? host : std::string();
}

// True when something already accepts connections at address:port. bind() alone
// does not tell: with SO_REUSEADDR, macOS lets 127.0.0.1:P and 0.0.0.0:P be
// bound by two servers, which then split the clients. For 0.0.0.0 the loopback
// address is asked, so a server on another single interface is not seen.
inline bool port_answers(const std::string& address, int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    sockaddr_in at{};
    at.sin_family = AF_INET;
    const char* target = address == kAllInterfaces ? "127.0.0.1" : address.c_str();
    const auto* sa = reinterpret_cast<const sockaddr*>(&at);
    // Connect from the address itself: on one this machine does not have, bind
    // fails at once, where connect would go out on the network and wait.
    bool answers = inet_pton(AF_INET, target, &at.sin_addr) == 1 &&
                   ::bind(fd, sa, sizeof(at)) == 0;
    at.sin_port = htons(static_cast<uint16_t>(port));
    answers = answers && ::connect(fd, sa, sizeof(at)) == 0;
    ::close(fd);
    return answers;
}

}  // namespace qinf::server
