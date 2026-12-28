// toolboxes/wavelet/tests/families_public_api_test.cpp
//
// Direct C++ API guard for toolboxes/wavelet/src/filter/families.cpp after the
// lift from adapter-only to the typed entry points
// numkit::wavelet::{dbwavf, coifwavf, symwavf, orthfilt}. Calls the public
// functions directly (not via the engine); reference values match the
// script-level *_test.cpp guards (MATLAB R2025b).

#include <keel/core.h>
#include <numkit/wavelet.hpp>
#include "test_engine.hpp"

#include <cmath>
#include <gtest/gtest.h>

using namespace numkit;

namespace {
double sumOf(const Value &v)
{
    double s = 0.0;
    for (keel::usize i = 0; i < v.numel(); ++i) s += v.data<keel::f64>()[i];
    return s;
}
} // namespace

TEST(WaveletFamiliesPublicApi, Dbwavf)
{
    numkit::test_support::TestEngine e;
    Value h = wavelet::dbwavf(Value::fromString("db2")); // mr defaulted (process default)
    ASSERT_EQ(h.numel(), 4u);
    EXPECT_NEAR(h.data<keel::f64>()[0], 0.341506, 1e-5);
    EXPECT_NEAR(h.data<keel::f64>()[3], -0.091506, 1e-5);
    EXPECT_NEAR(sumOf(h), 1.0, 1e-12);
    // 'haar' aliases 'db1'
    Value a = wavelet::dbwavf(Value::fromString("haar", e.allocator()), e.allocator());
    Value b = wavelet::dbwavf(Value::fromString("db1", e.allocator()), e.allocator());
    ASSERT_EQ(a.numel(), b.numel());
    for (keel::usize i = 0; i < a.numel(); ++i)
        EXPECT_DOUBLE_EQ(a.data<keel::f64>()[i], b.data<keel::f64>()[i]);
    EXPECT_ANY_THROW(keel::discard(wavelet::dbwavf(Value::fromString("sym4")))); // wrong family rejected
}

TEST(WaveletFamiliesPublicApi, CoifwavfSymwavf)
{
    numkit::test_support::TestEngine e;
    Value c = wavelet::coifwavf(Value::fromString("coif1", e.allocator()), e.allocator());
    ASSERT_EQ(c.numel(), 6u); // length 6K, K = 1
    EXPECT_NEAR(c.data<keel::f64>()[0], -0.051430, 1e-5);
    EXPECT_NEAR(c.data<keel::f64>()[2], 0.602859, 1e-5);
    EXPECT_NEAR(sumOf(c), 1.0, 1e-12);
    EXPECT_ANY_THROW(keel::discard(wavelet::coifwavf(Value::fromString("db2"))));

    Value s = wavelet::symwavf(Value::fromString("sym4", e.allocator()), e.allocator());
    ASSERT_EQ(s.numel(), 8u); // length 2N, N = 4
    EXPECT_NEAR(s.data<keel::f64>()[0], 0.022785, 1e-5);
    EXPECT_NEAR(s.data<keel::f64>()[7], -0.053574, 1e-5);
    EXPECT_NEAR(sumOf(s), 1.0, 1e-12);
    EXPECT_ANY_THROW(keel::discard(wavelet::symwavf(Value::fromString("coif1"))));
}

TEST(WaveletFamiliesPublicApi, Orthfilt)
{
    numkit::test_support::TestEngine e;
    auto [loD, hiD, loR, hiR] =
        wavelet::orthfilt<4>(wavelet::dbwavf(Value::fromString("db2")), e.allocator());
    ASSERT_EQ(loD.numel(), 4u);
    ASSERT_EQ(hiD.numel(), 4u);
    ASSERT_EQ(loR.numel(), 4u);
    ASSERT_EQ(hiR.numel(), 4u);
    // High-precision filter values (match orthfilt_test.cpp).
    EXPECT_NEAR(loD.data<keel::f64>()[0], -0.1294095225512603, 1e-12);
    EXPECT_NEAR(loD.data<keel::f64>()[3], 0.4829629131445341, 1e-12);
    EXPECT_NEAR(loR.data<keel::f64>()[0], 0.482963, 1e-5);
    EXPECT_NEAR(hiD.data<keel::f64>()[0], -0.482963, 1e-5);
    EXPECT_NEAR(hiR.data<keel::f64>()[0], -0.129410, 1e-5);
    // Lo_D == reverse(Lo_R), Hi_D == reverse(Hi_R).
    for (keel::usize k = 0; k < 4; ++k) {
        EXPECT_DOUBLE_EQ(loD.data<keel::f64>()[k], loR.data<keel::f64>()[3 - k]);
        EXPECT_DOUBLE_EQ(hiD.data<keel::f64>()[k], hiR.data<keel::f64>()[3 - k]);
    }
    // Empty scaling filter rejected.
    EXPECT_ANY_THROW(keel::discard(wavelet::orthfilt(Value::matrix(0, 0, ValueType::DOUBLE))));
}
