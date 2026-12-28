// toolboxes/wavelet/tests/haart_public_api_test.cpp
//
// Direct C++ API guard for haart / ihaart after the lift from adapter-only
// to numkit::wavelet::haart (HaartResult {a, d}) and ihaart (Value). The
// forward/inverse pair is exercised via round-trip reconstruction.

#include <keel/core.h>
#include <keel/math.h>
#include <numkit/wavelet.hpp>
#include "test_engine.hpp"

#include <cmath>
#include <gtest/gtest.h>

using namespace numkit;

namespace {
Value hv(Engine &e, const char *expr, const char *name)
{
    e.eval(std::string(name) + " = " + expr + ";");
    return *e.getVariable(name);
}
} // namespace

TEST(HaartPublicApi, Level1)
{
    numkit::test_support::TestEngine e;
    Value x = hv(e, "[1 2 3 4 5 6 7 8]", "x");
    auto [a, d] = wavelet::haart<2>(x, Value::scalar(1.0)); // level 1, mr defaulted
    ASSERT_EQ(a.numel(), 4u);
    EXPECT_NEAR(a.data<keel::f64>()[0], (1.0 + 2.0) / keel::sqrt(2.0), 1e-12);
    EXPECT_FALSE(d.isCell()); // level 1 -> plain matrix
    ASSERT_EQ(d.numel(), 4u);
    EXPECT_NEAR(d.data<keel::f64>()[0], (2.0 - 1.0) / keel::sqrt(2.0), 1e-12);
    // round-trip: ihaart(a, d) recovers x
    Value xr = wavelet::ihaart(a, d, Value::scalar(0.0), Value::fromString("noninteger"), e.allocator());
    ASSERT_EQ(xr.numel(), 8u);
    for (keel::usize i = 0; i < 8; ++i)
        EXPECT_NEAR(xr.data<keel::f64>()[i], x.data<keel::f64>()[i], 1e-12);
}

TEST(HaartPublicApi, MultiLevelAndInteger)
{
    numkit::test_support::TestEngine e;
    Value x = hv(e, "[1 2 3 4 5 6 7 8]", "x");
    // auto level (= 3 for length 8): final approximation is a scalar,
    // detail is a 3-element cell (d{1} finest).
    auto [ra, rd] = wavelet::haart<2>(x);
    EXPECT_EQ(ra.numel(), 1u);
    EXPECT_TRUE(rd.isCell());
    EXPECT_EQ(rd.numel(), 3u);
    Value xr = wavelet::ihaart(ra, rd, Value::scalar(0.0), Value::fromString("noninteger"), e.allocator());
    ASSERT_EQ(xr.numel(), 8u);
    for (keel::usize i = 0; i < 8; ++i)
        EXPECT_NEAR(xr.data<keel::f64>()[i], x.data<keel::f64>()[i], 1e-12);
    // integer lifting round-trips exactly too
    auto [ria, rid] = wavelet::haart<2>(x, Value::Empty, Value::fromString("integer"), e.allocator());
    Value xri = wavelet::ihaart(ria, rid, Value::scalar(0.0), Value::fromString("integer"), e.allocator());
    for (keel::usize i = 0; i < 8; ++i)
        EXPECT_NEAR(xri.data<keel::f64>()[i], x.data<keel::f64>()[i], 1e-9);
    // errors: odd-length haart; negative haart level; out-of-range ihaart level
    EXPECT_ANY_THROW(keel::discard(wavelet::haart(hv(e, "[1 2 3]", "xo"))));
    EXPECT_ANY_THROW(keel::discard(wavelet::haart(x, Value::scalar(-1.0))));
    EXPECT_ANY_THROW(keel::discard(wavelet::ihaart(ra, rd, Value::scalar(-1.0), Value(), e.allocator())));
    EXPECT_ANY_THROW(keel::discard(wavelet::ihaart(ra, rd, Value::scalar(99.0), Value(), e.allocator())));
}
