// Engine-free C++20 Value API smoke and contract tests for numkit::wavelet.

#include <numkit/wavelet.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <initializer_list>

namespace {

using numkit::Value;
using numkit::ValueType;

Value makeRow(std::initializer_list<double> xs)
{
    Value v = Value::matrix(1u, xs.size(), ValueType::DOUBLE);
    double *d = v.dataMut<keel::f64>();
    std::size_t i = 0;
    for (double x : xs) d[i++] = x;
    return v;
}

Value makeMat2x2(double a00, double a01, double a10, double a11)
{
    Value m = Value::matrix(2u, 2u, ValueType::DOUBLE);
    double *d = m.dataMut<keel::f64>();
    d[0] = a00;
    d[1] = a10;
    d[2] = a01;
    d[3] = a11;
    return m;
}

TEST(WaveletCppApiTest, FilterBanksAndFamilies)
{
    namespace wv = numkit::wavelet;

    auto [loD, hiD, loR, hiR] = wv::wfilters<4>(Value::fromString("db2"));
    ASSERT_EQ(loD.numel(), 4u);
    EXPECT_NEAR(loD.data<keel::f64>()[0], -0.1294095225512603, 1e-12);
    EXPECT_EQ(hiR.numel(), 4u);

    const Value dMat = wv::wfilters(Value::fromString("haar"), Value::fromString("d"));
    EXPECT_EQ(dMat.dims().rows(), 2u);
    EXPECT_EQ(dMat.dims().cols(), 2u);

    const Value sDb2 = wv::dbwavf(Value::fromString("db2"));
    EXPECT_EQ(sDb2.numel(), 4u);
    EXPECT_EQ(wv::coifwavf(Value::fromString("coif1")).numel(), 6u);
    EXPECT_EQ(wv::symwavf(Value::fromString("sym4")).numel(), 8u);

    auto [oLoD, oHiD, oLoR, oHiR] = wv::orthfilt<4>(sDb2);
    EXPECT_NEAR(oLoD.data<keel::f64>()[3], 0.4829629131445341, 1e-12);
    EXPECT_EQ(oLoR.numel(), 4u);
    EXPECT_EQ(oHiD.numel(), 4u);
    EXPECT_EQ(oHiR.numel(), 4u);

    const Value q = wv::qmf(makeRow({1.0, 2.0, 3.0, 4.0}));
    EXPECT_DOUBLE_EQ(q.data<keel::f64>()[0], 4.0);
    EXPECT_DOUBLE_EQ(q.data<keel::f64>()[1], -3.0);

    const Value r = wv::wrev(makeRow({1.0, 2.0, 3.0}));
    EXPECT_DOUBLE_EQ(r.data<keel::f64>()[0], 3.0);
    EXPECT_DOUBLE_EQ(r.data<keel::f64>()[2], 1.0);
}

TEST(WaveletCppApiTest, Dwt1DAndMultilevel)
{
    namespace wv = numkit::wavelet;

    const Value x = makeRow({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    const Value haar = Value::fromString("haar");

    auto [cA, cD] = wv::dwt<2>(x, haar);
    EXPECT_EQ(cA.numel(), 4u);
    EXPECT_EQ(cD.numel(), 4u);
    const Value rec1 = wv::idwt(cA, cD, haar);
    ASSERT_EQ(rec1.numel(), 8u);
    for (std::size_t i = 0; i < 8; ++i) EXPECT_NEAR(rec1.data<keel::f64>()[i], x.data<keel::f64>()[i], 1e-12);

    auto [C, L] = wv::wavedec<2>(x, Value::scalar(2.0), haar);
    const Value recM = wv::waverec(C, L, haar);
    ASSERT_EQ(recM.numel(), 8u);
    for (std::size_t i = 0; i < 8; ++i) EXPECT_NEAR(recM.data<keel::f64>()[i], x.data<keel::f64>()[i], 1e-12);

    const Value a1 = wv::appcoef(C, L, haar);
    EXPECT_EQ(a1.numel(), 2u);
    auto [d1, d2] = wv::detcoef<2>(C, L, makeRow({1.0, 2.0}));
    EXPECT_EQ(d1.numel(), 4u);
    EXPECT_EQ(d2.numel(), 2u);

    auto [Ea, Ed] = wv::wenergy<2>(C, L);
    EXPECT_NEAR(Ea.toScalar() + Ed.data<keel::f64>()[0] + Ed.data<keel::f64>()[1], 100.0, 1e-10);

    const Value up = wv::upcoef(Value::fromString("a"), Value::scalar(5.0), Value::fromString("db1"), Value::scalar(2.0));
    EXPECT_EQ(up.numel(), 4u);
    EXPECT_NEAR(up.data<keel::f64>()[0], 2.5, 1e-12);

    const Value wr = wv::wrcoef(Value::fromString("a"), C, L, haar, Value::scalar(0.0));
    EXPECT_EQ(wr.numel(), 8u);
    EXPECT_NEAR(wr.data<keel::f64>()[0], 1.0, 1e-12);

    EXPECT_DOUBLE_EQ(wv::wmaxlev(Value::scalar(64.0), Value::fromString("db2")).toScalar(), 4.0);
}

TEST(WaveletCppApiTest, Dwt2DAndHaarAndBoundary)
{
    namespace wv = numkit::wavelet;

    const Value mat = makeMat2x2(1.0, 2.0, 3.0, 4.0);
    const Value haar = Value::fromString("haar");

    auto [cA, cH, cV, cD] = wv::dwt2<4>(mat, haar);
    const Value rec2 = wv::idwt2(cA, cH, cV, cD, haar, makeRow({2.0, 2.0}));
    EXPECT_EQ(rec2.dims().rows(), 2u);
    EXPECT_EQ(rec2.dims().cols(), 2u);
    EXPECT_NEAR(rec2.data<keel::f64>()[0], 1.0, 1e-12);
    EXPECT_NEAR(rec2.data<keel::f64>()[3], 4.0, 1e-12);

    auto [C2, S2] = wv::wavedec2<2>(mat, Value::scalar(1.0), haar);
    const Value wr2 = wv::waverec2(C2, S2, haar);
    EXPECT_NEAR(wr2.data<keel::f64>()[0], 1.0, 1e-12);
    EXPECT_EQ(wv::appcoef2(C2, S2, haar, Value::scalar(1.0)).numel(), 1u);
    auto [dh, dv, dd] = wv::detcoef2<3>(Value::fromString("all"), C2, S2, Value::scalar(1.0));
    EXPECT_EQ(dh.numel(), 1u);
    EXPECT_EQ(dv.numel(), 1u);
    EXPECT_EQ(dd.numel(), 1u);

    const Value x8 = makeRow({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    auto [ha, hd] = wv::haart<2>(x8, Value::scalar(2.0), Value::fromString("integer"));
    const Value ihr = wv::ihaart(ha, hd, Value::scalar(0.0), Value::fromString("integer"));
    for (std::size_t i = 0; i < 8; ++i) EXPECT_NEAR(ihr.data<keel::f64>()[i], x8.data<keel::f64>()[i], 1e-12);

    EXPECT_EQ(wv::dyaddown(x8).numel(), 4u);
    EXPECT_EQ(wv::dyadup(makeRow({1.0, 2.0, 3.0})).numel(), 7u);
    EXPECT_EQ(wv::wkeep(x8, Value::scalar(4.0)).numel(), 4u);
    EXPECT_EQ(wv::wextend(Value::scalar(1.0), Value::fromString("sym"), x8, Value::scalar(2.0)).numel(), 12u);
}

TEST(WaveletCppApiTest, DenoisePacketsSwtModwtAndShapes)
{
    namespace wv = numkit::wavelet;

    const Value x8 = makeRow({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
    const Value db1 = Value::fromString("db1");

    EXPECT_NEAR(wv::wthresh(makeRow({3.0, -1.0}), Value::fromString("s"), Value::scalar(2.0)).data<keel::f64>()[0], 1.0, 1e-12);
    const Value shanOpt[1] = {Value::fromString("shannon")};
    EXPECT_NEAR(wv::wentropy(makeRow({1.0, 2.0, 3.0, 4.0}), shanOpt).toScalar(), -69.681618, 1e-4);
    auto [thr, sorh, keepapp] = wv::ddencmp<3>(Value::fromString("den"), Value::fromString("wv"), x8);
    EXPECT_GT(thr.toScalar(), 0.0);
    EXPECT_EQ(sorh.toString(), "s");
    EXPECT_DOUBLE_EQ(keepapp.toScalar(), 1.0);

    auto [C, L] = wv::wavedec<2>(x8, Value::scalar(2.0), db1);
    EXPECT_EQ(wv::wnoisest(C, L, makeRow({1.0, 2.0})).numel(), 2u);
    EXPECT_EQ(wv::wdenoise(x8).numel(), 8u);

    const Value wp = wv::wpdec(x8, Value::scalar(2.0), db1);
    EXPECT_EQ(wv::wpcoef(wp, Value::scalar(1.0)).numel(), 4u);
    EXPECT_EQ(wv::wprec(wp).numel(), 8u);
    auto [wps, caS, cdS] = wv::wpsplt<3>(wp, Value::scalar(3.0));
    EXPECT_EQ(caS.numel(), 1u);
    EXPECT_EQ(cdS.numel(), 1u);
    auto [bt, ent] = wv::besttree<2>(wp);
    EXPECT_EQ(wv::wprec(bt).numel(), 8u);
    EXPECT_GT(ent.numel(), 0u);

    auto [swa, swd] = wv::swt<2>(x8, Value::scalar(2.0), db1);
    EXPECT_EQ(swa.dims().rows(), 2u);
    EXPECT_EQ(swd.dims().cols(), 8u);
    const Value swc = wv::swt(x8, Value::scalar(2.0), db1);
    EXPECT_EQ(swc.dims().rows(), 3u);
    const Value irecS = wv::iswt(swc, db1);
    EXPECT_NEAR(irecS.data<keel::f64>()[0], 1.0, 1e-11);

    const Value mw = wv::modwt(x8, Value::fromString("db2"), Value::scalar(2.0));
    EXPECT_EQ(mw.dims().rows(), 3u);
    const Value imw = wv::imodwt(mw, Value::fromString("db2"));
    EXPECT_NEAR(imw.data<keel::f64>()[0], 1.0, 1e-11);

    auto [mPsi, mX] = wv::mexihat<2>(Value::scalar(-5.0), Value::scalar(5.0), Value::scalar(64.0));
    EXPECT_EQ(mPsi.numel(), 64u);
    EXPECT_EQ(mX.numel(), 64u);
    auto [moPsi, moX] = wv::morlet<2>(Value::scalar(-4.0), Value::scalar(4.0), Value::scalar(32.0));
    EXPECT_EQ(moPsi.numel(), 32u);
    EXPECT_NEAR(wv::meyeraux(Value::scalar(0.5)).toScalar(), 0.5, 1e-12);
    auto [shPsi, shX] = wv::shanwavf<2>(Value::scalar(-4.0), Value::scalar(4.0), Value::scalar(16.0), Value::scalar(1.0), Value::scalar(1.5));
    EXPECT_EQ(shPsi.numel(), 16u);
    EXPECT_EQ(shX.numel(), 16u);
    auto [cmPsi, cmX] = wv::cmorwavf<2>(Value::scalar(-4.0), Value::scalar(4.0), Value::scalar(16.0));
    EXPECT_EQ(cmPsi.numel(), 16u);
    EXPECT_EQ(cmX.numel(), 16u);
    auto [fbPsi, fbX] = wv::fbspwavf<2>(Value::scalar(-4.0), Value::scalar(4.0), Value::scalar(16.0), Value::scalar(2.0), Value::scalar(1.0), Value::scalar(1.5));
    EXPECT_EQ(fbPsi.numel(), 16u);
    EXPECT_EQ(fbX.numel(), 16u);
    auto [gaPsi, gaX] = wv::gauswavf<2>(Value::scalar(-5.0), Value::scalar(5.0), Value::scalar(16.0), Value::scalar(2.0));
    EXPECT_EQ(gaPsi.numel(), 16u);
    EXPECT_EQ(gaX.numel(), 16u);
    auto [cgPsi, cgX] = wv::cgauwavf<2>(Value::scalar(-5.0), Value::scalar(5.0), Value::scalar(16.0), Value::scalar(2.0));
    EXPECT_EQ(cgPsi.numel(), 16u);
    EXPECT_EQ(cgX.numel(), 16u);

    auto [cf, cx, cr] = wv::centfrq<3>(Value::fromString("db4"), Value::scalar(5.0), Value::fromString("plot"));
    EXPECT_NEAR(cf.toScalar(), 5.0 / 7.0, 1e-12);
    EXPECT_EQ(cx.numel(), 225u);
    EXPECT_GT(cr.numel(), 0u);
    EXPECT_NEAR(wv::scal2frq(Value::scalar(4.0), Value::fromString("db4")).toScalar(), 5.0 / 28.0, 1e-12);

    const Value sig16 = makeRow({1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1, 0});
    auto [cfs, freqs, coi] = wv::cwt<3>(sig16);
    EXPECT_EQ(cfs.dims().cols(), 16u);
    EXPECT_EQ(freqs.numel(), cfs.dims().rows());
    EXPECT_EQ(coi.numel(), 16u);
}

} // namespace
