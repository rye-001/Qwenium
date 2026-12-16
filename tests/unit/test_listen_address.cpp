// --host values and the busy-port check (server/listen_address.h).
#include "gtest/gtest.h"

#include "server/listen_address.h"

using namespace qinf::server;

namespace {
// A listener on address, on a port the system picks.
struct Listener {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    int port = 0;
    explicit Listener(const char* address) {
        sockaddr_in at{};
        at.sin_family = AF_INET;
        inet_pton(AF_INET, address, &at.sin_addr);
        socklen_t len = sizeof(at);
        EXPECT_EQ(0, ::bind(fd, reinterpret_cast<sockaddr*>(&at), len));
        EXPECT_EQ(0, ::listen(fd, 8));
        EXPECT_EQ(0, ::getsockname(fd, reinterpret_cast<sockaddr*>(&at), &len));
        port = ntohs(at.sin_port);
    }
    ~Listener() { ::close(fd); }
};
}  // namespace

TEST(ListenAddress, TakesIPv4AndLocalhostAndRefusesTheRest) {
    EXPECT_EQ("0.0.0.0", listen_address("0.0.0.0"));
    EXPECT_EQ("127.0.0.1", listen_address("127.0.0.1"));
    EXPECT_EQ("127.0.0.1", listen_address("localhost"));
    for (const char* bad : {"", "::1", "example.com", "127.0.0", "127.0.0.1:8080"})
        EXPECT_EQ("", listen_address(bad)) << bad;
}

TEST(ListenAddress, SeesAServerOnTheOtherKindOfAddress) {
    const Listener all("0.0.0.0"), loopback("127.0.0.1");
    EXPECT_TRUE(port_answers("127.0.0.1", all.port));
    EXPECT_TRUE(port_answers("0.0.0.0", loopback.port));
}

TEST(ListenAddress, AFreePortDoesNotAnswer) {
    int port;
    { port = Listener("127.0.0.1").port; }
    EXPECT_FALSE(port_answers("127.0.0.1", port));
    EXPECT_FALSE(port_answers("0.0.0.0", port));
}

// 192.0.2.1 is reserved for documentation; no machine has it.
TEST(ListenAddress, AnAddressOfAnotherMachineIsNotContacted) {
    EXPECT_FALSE(port_answers("192.0.2.1", 80));
}
