// toolboxes/wavelet/tests/qmf_wrev_public_api_test.cpp
//
// Direct C++ API guard for toolboxes/wavelet/src/filter/qmf.cpp after the lift
// from adapter-only to numkit::wavelet::{wrev, qmf}. Calls the public
// functions directly; reference values match the script-level
// wrev_test.cpp / qmf_test.cpp guards (MATLAB R2025b).

#include <numkit/wavelet.hpp>
#include "test_engine.hpp"

#include <gtest/gtest.h>

using namespace numkit;

namespace {
Value qvar(Engine &e, const char *expr, const char *name)
{
    e.eval(std::string(name) + " = " + expr + ";");
    return *e.getVariable(name);
}
} // namespace

TEST(QmfWrevPublicApi, Wrev)
{
    numkit::test_support::TestEngine e;
    // row vector reverse (mr defaulted)
    Value y = wavelet::wrev(qvar(e, "[1 2 3 4 5]", "x"));
    ASSERT_EQ(y.numel(), 5u);
    EXPECT_EQ(y.dims().rows(), 1u);
    EXPECT_DOUBLE_EQ(y.data<keel::f64>()[0], 5.0);
    EXPECT_DOUBLE_EQ(y.data<keel::f64>()[4], 1.0);
    // column preserves shape
    Value yc = wavelet::wrev(qvar(e, "[1;2;3]", "xc"), e.allocator());
    EXPECT_EQ(yc.dims().rows(), 3u);
    EXPECT_EQ(yc.dims().cols(), 1u);
    EXPECT_DOUBLE_EQ(yc.data<keel::f64>()[0], 3.0);
    // matrix -> per-column reverse (flipud): [1 2;3 4] -> [3 4;1 2]
    Value ym = wavelet::wrev(qvar(e, "[1 2; 3 4]", "m"), e.allocator());
    EXPECT_DOUBLE_EQ(ym.data<keel::f64>()[0], 3.0); // (1,1)
    EXPECT_DOUBLE_EQ(ym.data<keel::f64>()[1], 1.0); // (2,1)
    // complex preserved
    Value ycx = wavelet::wrev(qvar(e, "[1+2i, 3-4i]", "xx"), e.allocator());
    ASSERT_TRUE(ycx.isComplex());
    EXPECT_DOUBLE_EQ(ycx.data<keel::c64>()[0].real(), 3.0);
    EXPECT_DOUBLE_EQ(ycx.data<keel::c64>()[0].imag(), -4.0);
}

TEST(QmfWrevPublicApi, Qmf)
{
    numkit::test_support::TestEngine e;
    // default parity p = 0, mr defaulted
    Value y = wavelet::qmf(qvar(e, "[1 2 3 4 5]", "x"));
    ASSERT_EQ(y.numel(), 5u);
    EXPECT_DOUBLE_EQ(y.data<keel::f64>()[0], 5.0);
    EXPECT_DOUBLE_EQ(y.data<keel::f64>()[1], -4.0);
    EXPECT_DOUBLE_EQ(y.data<keel::f64>()[4], 1.0);
    // parity p = 1 negates the whole result
    Value y1 = wavelet::qmf(qvar(e, "[1 2 3 4 5]", "x1"), Value::scalar(1.0), e.allocator());
    EXPECT_DOUBLE_EQ(y1.data<keel::f64>()[0], -5.0);
    EXPECT_DOUBLE_EQ(y1.data<keel::f64>()[1], 4.0);
    // column preserves shape
    Value yc = wavelet::qmf(qvar(e, "[1;2;3]", "xc"), Value::scalar(0.0), e.allocator());
    EXPECT_EQ(yc.dims().rows(), 3u);
    EXPECT_EQ(yc.dims().cols(), 1u);
    EXPECT_DOUBLE_EQ(yc.data<keel::f64>()[0], 3.0);
    EXPECT_DOUBLE_EQ(yc.data<keel::f64>()[1], -2.0);
}
