// toolboxes/wavelet/tests/wrcoef_test.cpp
//
// Backfill gtest for toolboxes/wavelet/src/dwt/wrcoef.cpp::wrcoef.

#include <numkit/bundle/standard_engine.hpp>
#include <numkit/wavelet.hpp>
#include <gtest/gtest.h>
#include <numkit/value/subscripts.hpp>

using namespace numkit;

class WrcoefTest : public ::testing::Test
{
public:
    StandardEngine engine;
    void SetUp() override
    {
        engine.eval("v10 = [1:16];");
        engine.eval("[c, l] = wavedec(v10, 3, 'haar');");
    }
    Value eval(const std::string &c) { return engine.eval(c); }
    double evalScalar(const std::string &c) { return eval(c).toScalar(); }
};

TEST_F(WrcoefTest, ApproximationLevel3)
{
    eval("a3 = wrcoef('a', c, l, 'haar', 3);");
    // Haar level-3 approximation = average of first 8 / last 8
    EXPECT_DOUBLE_EQ(evalScalar("a3(1)"), 4.5);
    EXPECT_DOUBLE_EQ(evalScalar("a3(8)"), 4.5);
    EXPECT_DOUBLE_EQ(evalScalar("a3(9)"), 12.5);
}

TEST_F(WrcoefTest, ApproximationLevel0EqualsOriginal)
{
    eval("a0 = wrcoef('a', c, l, 'haar', 0);");
    for (int k = 1; k <= 16; ++k) {
        EXPECT_NEAR(evalScalar("a0(" + std::to_string(k) + ")"),
                    static_cast<double>(k), 1e-10);
    }
}

TEST_F(WrcoefTest, IdentitySumOfBands)
{
    // a3 + d1 + d2 + d3 == original signal
    eval("recon = wrcoef('a', c, l, 'haar', 3) + wrcoef('d', c, l, 'haar', 1) + "
         "wrcoef('d', c, l, 'haar', 2) + wrcoef('d', c, l, 'haar', 3);");
    eval("a0 = wrcoef('a', c, l, 'haar', 0);");
    EXPECT_NEAR(evalScalar("max(abs(recon - a0))"), 0.0, 1e-10);
}

TEST_F(WrcoefTest, DefaultLevelEqualsMaxLevel)
{
    eval("a_def = wrcoef('a', c, l, 'haar'); a3 = wrcoef('a', c, l, 'haar', 3);");
    EXPECT_DOUBLE_EQ(evalScalar("max(abs(a_def - a3))"), 0.0);
}

TEST_F(WrcoefTest, BadTypeRejected)
{
    EXPECT_THROW(eval("wrcoef('x', c, l, 'haar', 1);"), numkit::Error);
}

TEST_F(WrcoefTest, DetailLevelZeroRejected)
{
    EXPECT_THROW(eval("wrcoef('d', c, l, 'haar', 0);"), numkit::Error);
    const Value c = *engine.getVariable("c");
    const Value l = *engine.getVariable("l");
    EXPECT_THROW(keel::discard(wavelet::wrcoef(Value::fromString("x"), c, l, Value::fromString("haar"), Value::scalar(1.0), Value(), engine.allocator())), numkit::Error);
    EXPECT_THROW(keel::discard(wavelet::wrcoef(Value::fromString("a"), c, l, Value::fromString("haar"), Value::scalar(-2.0), Value(), engine.allocator())), numkit::Error);
    Value aUpper = wavelet::wrcoef(Value::fromString("A"), c, l, Value::fromString("haar"), Value::scalar(3.0), Value(), engine.allocator());
    EXPECT_DOUBLE_EQ(elemAsDouble(aUpper, 0), 4.5);
}

TEST_F(WrcoefTest, TwoFilterFormMatchesWaveletName)
{
    eval("[~, ~, Lo_R, Hi_R] = wfilters('db2');");
    eval("[C, L] = wavedec(v10, 3, 'db2');");
    for (int n = 1; n <= 3; ++n) {
        const std::string ns = std::to_string(n);
        eval("a_name = wrcoef('a', C, L, 'db2', " + ns + ");");
        eval("a_filt = wrcoef('a', C, L, Lo_R, Hi_R, " + ns + ");");
        EXPECT_DOUBLE_EQ(evalScalar("max(abs(a_filt - a_name))"), 0.0);

        eval("d_name = wrcoef('d', C, L, 'db2', " + ns + ");");
        eval("d_filt = wrcoef('d', C, L, Lo_R, Hi_R, " + ns + ");");
        EXPECT_DOUBLE_EQ(evalScalar("max(abs(d_filt - d_name))"), 0.0);
    }
    eval("a_def_name = wrcoef('a', C, L, 'db2');");
    eval("a_def_filt = wrcoef('a', C, L, Lo_R, Hi_R);");
    EXPECT_DOUBLE_EQ(evalScalar("max(abs(a_def_filt - a_def_name))"), 0.0);

    eval("d_def_name = wrcoef('d', C, L, 'db2');");
    eval("d_def_filt = wrcoef('d', C, L, Lo_R, Hi_R);");
    EXPECT_DOUBLE_EQ(evalScalar("max(abs(d_def_filt - d_def_name))"), 0.0);
}
