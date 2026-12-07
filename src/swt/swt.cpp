// toolboxes/wavelet/src/swt/swt.cpp
//
// Stationary (à trous) wavelet transform: same length as the input at
// every level, no decimation. The forward analyses with dilated
// filters at each level (zeros inserted between taps); the inverse is
// the *transpose* of the forward operator, divided by 2 to cancel the
// per-level redundancy.
//
// Forward (correlation, periodic boundary, dilation 2^k at level k+1):
//   a_{k+1}[n] = sum_l Lo_D[l] · a_k[(n + l·2^k) mod N]
//   d_{k+1}[n] = sum_l Hi_D[l] · a_k[(n + l·2^k) mod N]
//
// In matrix form a = H·a_prev, d = G·a_prev with H, G circulant
// shifted-stride filters. SWT preserves dim per band per level, so
// H·Hᵀ + G·Gᵀ = 2·I. Hence the exact inverse is
//   a_prev = (1/2)·(Hᵀ·a + Gᵀ·d)
// and the transpose of a "look-forward" correlation is a "look-back"
// correlation with the same coefficients:
//   a_prev[n] = (1/2)·{ sum_l Lo_D[l] · a[(n − l·2^k) mod N]
//                     + sum_l Hi_D[l] · d[(n − l·2^k) mod N] }
//
// MATLAB layout returned/consumed:
//   row 1..n : details   (level 1 = finest, level n = coarsest)
//   row n+1  : approximation at level n

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/algo.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/memory.h>
#include <keel/complex.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/vmath.h>
#include <stem/wavelet.h>
#include <numkit/wavelet/swt/swt.hpp>
#include <numkit/wavelet/filter/wfilters.hpp>
#include <numkit/wavelet/internal/type_gates.hpp>

#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>


namespace numkit::wavelet {

namespace {

void swtAD_argcheck(const Value &x, keel::i32 n,
                    keel::ArrayRef<keel::f64> Lo_D,
                    keel::ArrayRef<keel::f64> Hi_D)
{
    if (n < 1)
        throw Error("swt: level must be ≥ 1",
                    0, 0, "swt", "", "numkit:swt:level");
    if (Lo_D.size() < 2 || Lo_D.size() % 2 != 0 || Lo_D.size() != Hi_D.size())
        throw Error("swt: filter vectors must have matching even length >= 2",
                    0, 0, "swt", "", "numkit:swt:filter");
    const keel::usize N = x.numel();
    if (N > 0) {
        const keel::usize needed = keel::as<keel::usize>(1) << n;
        if (N % needed != 0)
            throw Error("swt: signal length must be divisible by 2^n",
                        0, 0, "swt", "", "numkit:swt:size");
    }
}

void modwt_argcheck(keel::i32 n)
{
    if (n < 1)
        throw Error("modwt: level must be ≥ 1",
                    0, 0, "modwt", "", "numkit:modwt:level");
}

void imodwt_argcheck(const Value &swc)
{
    internal::requireWaveClass(swc, "imodwt", "W", 1,
                               internal::WvClasses::FloatOnly,
                               /*allowComplex=*/true);
    const keel::usize H = swc.dims().rows();
    const keel::usize N = swc.dims().cols();
    if (H < 2 || N < 2)
        throw Error(keel::format("imodwt: W must be at least 2-by-2 (got a {} array).",
                                 internal::shapeOf(swc)),
                    0, 0, "imodwt", "", "numkit:imodwt:size");
}

} // anonymous

keel::Pair<Value, Value> swtAD(const Value &x, keel::i32 n,
                              keel::ArrayRef<keel::f64> Lo_D,
                              keel::ArrayRef<keel::f64> Hi_D,
                              keel::Allocator *mr)
{
    swtAD_argcheck(x, n, Lo_D, Hi_D);
    const keel::usize N = x.numel();
    if (N == 0) {
        return {Value::matrix(keel::as<keel::usize>(n), 0, ValueType::DOUBLE, mr),
                Value::matrix(keel::as<keel::usize>(n), 0, ValueType::DOUBLE, mr)};
    }

    auto scratch = keel::get_scratch(mr);
    auto resR = stem::wavelet::swt_ad(x.viewDouble(scratch), keel::as<keel::i32>(n), Lo_D, Hi_D, mr);
    if (!resR.is_ok())
        throw Error("swt: signal length must be divisible by 2^n",
                    0, 0, "swt", "", "numkit:swt:size");
    const auto &res = *resR;
    Value swa = Value::matrix(res.levels, res.length, ValueType::DOUBLE, mr);
    Value swd = Value::matrix(res.levels, res.length, ValueType::DOUBLE, mr);
    const keel::usize total = res.levels * res.length;
    if (total > 0) {
        keel::copy(res.swa.begin(), res.swa.end(), swa.doubleDataMut());
        keel::copy(res.swd.begin(), res.swd.end(), swd.doubleDataMut());
    }
    return {keel::move(swa), keel::move(swd)};
}

keel::Pair<Value, Value> swtAD(const Value &x, keel::i32 n, keel::StringRef wname,
                              keel::Allocator *mr)
{
    auto fb = wavelet_filters(wname);
    return swtAD(x, n, fb.Lo_D, fb.Hi_D, mr);
}

Value swt(const Value &x, keel::i32 n, keel::ArrayRef<keel::f64> Lo_D,
          keel::ArrayRef<keel::f64> Hi_D, keel::Allocator *mr)
{
    if (n < 1)
        throw Error("swt: level must be ≥ 1",
                    0, 0, "swt", "", "numkit:swt:level");
    const keel::usize N = x.numel();
    if (N == 0)
        return Value::matrix(keel::as<keel::usize>(n + 1), 0,
                             ValueType::DOUBLE, mr);

    auto [swa, swd] = swtAD(x, n, Lo_D, Hi_D, mr);
    const keel::usize H = keel::as<keel::usize>(n);
    Value out = Value::matrix(keel::as<keel::usize>(n + 1), N,
                              ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    const keel::f64 *dd = swd.doubleData();
    const keel::f64 *ad = swa.doubleData();
    for (keel::usize c = 0; c < N; ++c) {
        keel::copy(dd + c * H, dd + (c + 1) * H, od + c * (H + 1));
        od[c * (H + 1) + H] = ad[c * H + H - 1];
    }
    return out;
}

Value swt(const Value &x, keel::i32 n, keel::StringRef wname, keel::Allocator *mr)
{
    auto fb = wavelet_filters(wname);
    return swt(x, n, fb.Lo_D, fb.Hi_D, mr);
}

namespace {

Value iswtPhase(Value aRow, const Value &dSrc, keel::usize n,
                keel::ArrayRef<keel::f64> LoR,
                keel::ArrayRef<keel::f64> HiR,
                keel::Allocator *mr)
{
    const keel::usize H = dSrc.dims().rows();
    const keel::usize N = aRow.numel();
    {
        keel::usize need = 1;
        for (keel::usize k = 0; k < n; ++k) {
            need <<= 1;
            if (need > N) {
                throw Error(keel::format("iswt: the coefficients must have at least {} "
                                         "columns for {} levels (got {}).",
                                         need, n, N),
                            0, 0, "iswt", "", "numkit:iswt:expectedVector");
            }
        }
    }
    if (N == 0)
        return Value::matrix(1, 0, ValueType::DOUBLE, mr);

    const keel::usize ext = LoR.size() / 2;
    Value a = keel::move(aRow);
    auto scratch = keel::get_scratch(mr);
    const auto dv = dSrc.viewDouble(scratch);

    for (keel::usize k = n; k >= 1; --k) {
        const keel::usize step = keel::as<keel::usize>(1) << (k - 1);
        for (keel::usize first = 1; first <= step; ++first) {
            const keel::usize lon = (N - first) / step + 1;
            const keel::usize mE = (lon + 1) / 2, mO = lon / 2;
            if (ext > 2 * mE || ext > 2 * mO) {
                const keel::usize un = (ext > 2 * mE) ? (2 * mE) : (2 * mO);
                throw Error(keel::format("iswt: the 'per' extension of a length-{} "
                                         "subsequence by {} samples exceeds its length "
                                         "(wavelet filter too long for {} columns at {} rows).",
                                         un, ext, N, H),
                            0, 0, "iswt", "", "numkit:iswt:badsubscript");
            }
            keel::Array<keel::f64> ae(mE, 0.0, scratch.allocator());
            keel::Array<keel::f64> de(mE, 0.0, scratch.allocator());
            keel::Array<keel::f64> ao(mO, 0.0, scratch.allocator());
            keel::Array<keel::f64> doo(mO, 0.0, scratch.allocator());
            keel::Array<keel::f64> phaseOut(lon, 0.0, scratch.allocator());
            for (keel::usize j = 0; j < lon; ++j) {
                const keel::usize col = first - 1 + j * step;
                const keel::f64 dval = dv[col * H + (k - 1)];
                if (j % 2 == 0) { ae[j / 2] = a.elemAsDouble(col); de[j / 2] = dval; }
                else            { ao[j / 2] = a.elemAsDouble(col); doo[j / 2] = dval; }
            }
            (void)stem::wavelet::iswt_phase_step(
                ae.as_ref(), de.as_ref(), ao.as_ref(), doo.as_ref(), LoR, HiR,
                phaseOut.as_mut_ref(), scratch.allocator());
            for (keel::usize j = 0; j < lon; ++j) {
                internal::storeElem(a, first - 1 + j * step, phaseOut[j]);
            }
        }
    }
    return a;
}

} // anonymous

Value iswt(const Value &swc, keel::ArrayRef<keel::f64> Lo_R,
           keel::ArrayRef<keel::f64> Hi_R, keel::Allocator *mr)
{
    if (Lo_R.size() < 2 || Lo_R.size() % 2 != 0 || Lo_R.size() != Hi_R.size())
        throw Error("iswt: filter vectors must have matching even length >= 2",
                    0, 0, "iswt", "", "numkit:iswt:filter");
    internal::requireNonempty(swc, "iswt", "SWC", 1);
    internal::requireWaveClass(swc, "iswt", "SWC", 1,
                               internal::WvClasses::IntWavelet);
    const keel::usize H = swc.dims().rows();
    const keel::usize N = swc.dims().cols();
    if (H < 2)
        return internal::copyInClass(swc, mr);      // identity (0 levels)
    const keel::usize n = H - 1;

    auto scratch = keel::get_scratch(mr);
    const auto sv = swc.viewDouble(scratch);
    Value aRow = Value::matrix(1, N, swc.type(), mr);
    for (keel::usize c = 0; c < N; ++c)
        internal::storeElem(aRow, c, sv[c * H + n]);
    return iswtPhase(keel::move(aRow), swc, n, Lo_R, Hi_R, mr);
}

Value iswt(const Value &swc, keel::StringRef wname, keel::Allocator *mr)
{
    auto fb = wavelet_filters(wname);
    return iswt(swc, fb.Lo_R, fb.Hi_R, mr);
}

Value iswt(const Value &swa, const Value &swd,
           keel::ArrayRef<keel::f64> Lo_R,
           keel::ArrayRef<keel::f64> Hi_R,
           keel::Allocator *mr)
{
    if (Lo_R.size() < 2 || Lo_R.size() % 2 != 0 || Lo_R.size() != Hi_R.size())
        throw Error("iswt: filter vectors must have matching even length >= 2",
                    0, 0, "iswt", "", "numkit:iswt:filter");
    internal::requireNonempty(swa, "iswt", "SWA", 1);
    internal::requireWaveClass(swa, "iswt", "SWA", 1,
                               internal::WvClasses::IntWavelet);
    internal::requireNonempty(swd, "iswt", "SWD", 2);
    internal::requireWaveClass(swd, "iswt", "SWD", 2,
                               internal::WvClasses::IntWavelet);
    if (swa.dims().cols() != swd.dims().cols())
        throw Error(keel::format("iswt: the number of columns of SWA ({}) and SWD ({}) "
                                 "must be the same.",
                                 swa.dims().cols(), swd.dims().cols()),
                    0, 0, "iswt", "", "numkit:iswt:InvSWTCSize");
    const keel::usize n = swd.dims().rows();
    const keel::usize N = swd.dims().cols();

    auto scratch = keel::get_scratch(mr);
    const auto av = swa.viewDouble(scratch);
    Value aRow = Value::matrix(1, N, swa.type(), mr);
    const keel::usize aH = swa.dims().rows();
    for (keel::usize c = 0; c < N; ++c)
        internal::storeElem(aRow, c, av[c * aH + aH - 1]);
    if (n == 0)
        return aRow;
    return iswtPhase(keel::move(aRow), swd, n, Lo_R, Hi_R, mr);
}

Value iswt(const Value &swa, const Value &swd, keel::StringRef wname,
           keel::Allocator *mr)
{
    auto fb = wavelet_filters(wname);
    return iswt(swa, swd, fb.Lo_R, fb.Hi_R, mr);
}

Value modwt(const Value &x, keel::i32 n, keel::StringRef wname, keel::Allocator *mr)
{
    modwt_argcheck(n);
    const keel::usize N = x.numel();
    if (N == 0)
        return Value::matrix(keel::as<keel::usize>(n + 1), 0,
                             ValueType::DOUBLE, mr);

    auto fb = wavelet_filters(wname);
    stem::wavelet::FilterBank kfb;
    kfb.lo_d = keel::move(fb.Lo_D);
    kfb.hi_d = keel::move(fb.Hi_D);
    kfb.lo_r = keel::move(fb.Lo_R);
    kfb.hi_r = keel::move(fb.Hi_R);
    auto scratch = keel::get_scratch(mr);
    auto wRes = stem::wavelet::modwt(x.viewDouble(scratch), keel::as<keel::i32>(n), kfb, mr);
    if (!wRes.is_ok())
        throw Error("modwt: failed to compute MODWT",
                    0, 0, "modwt", "", "numkit:modwt:failed");
    const auto &w = wRes->w;
    Value out = Value::matrix(keel::as<keel::usize>(n + 1), N, ValueType::DOUBLE, mr);
    if (!w.empty()) keel::copy(w.begin(), w.end(), out.doubleDataMut());
    return out;
}

Value imodwt(const Value &swc, keel::StringRef wname, keel::Allocator *mr)
{
    imodwt_argcheck(swc);
    const keel::usize H = swc.dims().rows();
    const keel::usize N = swc.dims().cols();
    const keel::usize total = H * N;

    auto fb = wavelet_filters(wname);
    stem::wavelet::FilterBank kfb;
    kfb.lo_d = keel::move(fb.Lo_D);
    kfb.hi_d = keel::move(fb.Hi_D);
    kfb.lo_r = keel::move(fb.Lo_R);
    kfb.hi_r = keel::move(fb.Hi_R);

    auto scratch = keel::get_scratch(mr);
    const bool cplx = swc.type() == ValueType::COMPLEX;
    if (!cplx) {
        auto aRRes = stem::wavelet::imodwt(keel::MatRef<keel::f64>(swc.viewDouble(scratch), H, N), kfb, mr);
        if (!aRRes.is_ok())
            throw Error("imodwt: failed to reconstruct MODWT",
                        0, 0, "imodwt", "", "numkit:imodwt:size");
        const auto &aR = *aRRes;
        Value y = Value::matrix(1, N, swc.type(), mr);
        for (keel::usize i = 0; i < N; ++i)
            internal::storeElem(y, i, aR[i]);
        return y;
    }

    keel::Array<keel::f64> wR(total, scratch.allocator());
    keel::Array<keel::f64> wI(total, scratch.allocator());
    keel::vmath::real(swc.complexData(), wR.data(), total);
    keel::vmath::imag(swc.complexData(), wI.data(), total);
    auto aRRes = stem::wavelet::imodwt(keel::MatRef<keel::f64>(wR.as_ref(), H, N), kfb, mr);
    auto aIRes = stem::wavelet::imodwt(keel::MatRef<keel::f64>(wI.as_ref(), H, N), kfb, mr);
    if (!aRRes.is_ok() || !aIRes.is_ok())
        throw Error("imodwt: failed to reconstruct MODWT",
                    0, 0, "imodwt", "", "numkit:imodwt:size");
    Value y = Value::complexMatrix(1, N, mr);
    keel::vmath::pack_complex(aRRes->data(), aIRes->data(), y.complexDataMut(), N);
    return y;
}

} // namespace numkit::wavelet
