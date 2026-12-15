// 2-D separable DWT/IDWT and multilevel 2-D transforms.

#include "wavelet_internal.hpp"
#include <keel/core.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::wavelet {

namespace {

void parseSizArg(const Value &siz,
                 keel::i64 &outRows,
                 keel::i64 &outCols)
{
    outRows = -1;
    outCols = -1;
    if (siz.isUnset() || siz.isEmpty() || siz.isText()) return;
    if (siz.isComplex()) {
        throw Error("idwt2: input 6 (SIZ) must be real.", 0, 0, "idwt2", "", "numkit:idwt2:mustBeReal");
    }
    if (!siz.isNumeric() && !siz.isLogical()) {
        throw Error("idwt2: input 6 (SIZ) must be a real numeric two-element [rows cols] size vector.",
                    0, 0, "idwt2", "", "numkit:idwt2:size");
    }
    if (siz.numel() < 2u) {
        throw Error("idwt2: input 6 (SIZ) must be a two-element [rows cols] size vector.",
                    0, 0, "idwt2", "", "numkit:idwt2:size");
    }
    keel::ArenaTemp scratch = keel::get_scratch();
    const auto sv = coerce::viewDouble(siz, scratch);
    const keel::f64 r = sv[0];
    const keel::f64 c = sv[1];
    if (!keel::is_finite(r) || !keel::is_integer(r) || r < 0.0 || r > 9007199254740992.0 ||
        !keel::is_finite(c) || !keel::is_integer(c) || c < 0.0 || c > 9007199254740992.0) {
        throw Error("idwt2: input 6 (SIZ) elements must be finite non-negative integers.",
                    0, 0, "idwt2", "", "numkit:idwt2:size");
    }
    outRows = keel::as<keel::i64>(r);
    outCols = keel::as<keel::i64>(c);
}

Value appcoef2WithFilters(const Value &c,
                           const Value &s,
                           keel::ArrayRef<keel::f64> loR,
                           keel::ArrayRef<keel::f64> hiR,
                           keel::i32 level,
                           keel::Allocator *mr)
{
    if (loR.size() < 2u || hiR.size() != loR.size()) {
        throw Error("appcoef2: filter length < 2 or Lo_R/Hi_R mismatch",
                    0, 0, "appcoef2", "", "numkit:appcoef2:filt");
    }
    const auto bk = internal::readBookkeeping2D(s, "appcoef2", "numkit:appcoef2:size", mr);
    const keel::i32 nMax = keel::as<keel::i32>(bk.rows.size()) - 2;
    const keel::i32 target = (level < 0) ? nMax : level;
    if (target < 0 || target > nMax) {
        throw Error("appcoef2: level out of range [0, N]", 0, 0, "appcoef2", "", "numkit:appcoef2:level");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto rRes = stem::wavelet::appcoef2(coerce::viewDouble(c, scratch), bk.rows.as_ref(), bk.cols.as_ref(),
                                        loR, hiR, target, mr);
    if (!rRes.is_ok()) {
        throw Error("appcoef2: C/S bounds mismatch", 0, 0, "appcoef2", "", "numkit:appcoef2:size");
    }
    return internal::matFromReal(rRes->out.as_ref(), rRes->rows, rRes->cols, ValueType::DOUBLE, mr);
}

Value detcoef2Extract(stem::wavelet::Detail2D kind,
                      const Value &c,
                      const stem::wavelet::Bookkeeping2D &bk,
                      keel::i32 level,
                      keel::Allocator *mr)
{
    const auto sl = stem::wavelet::detcoef2_slice(bk.rows.as_ref(), bk.cols.as_ref(), kind, level);
    if (!sl.is_ok()) {
        throw Error("detcoef2: level out of range [1, N]", 0, 0, "detcoef2", "", "numkit:detcoef2:level");
    }
    const keel::usize need = sl->offset + sl->rows * sl->cols;
    if (need > c.numel()) {
        throw Error(keel::format("detcoef2: C is too short for the sizes in S (needed {} elements, got {}).",
                                 need, c.numel()),
                    0, 0, "detcoef2", "", "numkit:detcoef2:size");
    }
    return internal::sliceContiguous(c, sl->offset, sl->rows, sl->cols, mr);
}

} // namespace

void dwt2(const Value &x,
          const Value &wnameOrLo,
          keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs,
          keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 5u, "dwt2");
    keel::Array<keel::f64> loStorage(mr);
    keel::Array<keel::f64> hiStorage(mr);
    stem::wavelet::ExtendMode mode = stem::wavelet::ExtendMode::Sym;
    if (wnameOrLo.isText()) {
        mode = internal::parseModeOpt("dwt2", opts, 3u);
        auto fb = internal::lookupFilterBank(wnameOrLo.toString(), mr);
        loStorage = keel::move(fb.lo_d);
        hiStorage = keel::move(fb.hi_d);
    } else {
        if (opts.empty() || opts[0].isText()) {
            throw Error("dwt2: custom-filter form requires (X, Lo_D, Hi_D)",
                        0, 0, "dwt2", "", "numkit:dwt2:nargin");
        }
        mode = internal::parseModeOpt("dwt2", opts.slice(1u), 4u);
        loStorage = internal::readRealFilterVec(wnameOrLo, "dwt2", "numkit:dwt2:filt",
                                                "dwt2: filter coefficients must be real numeric");
        hiStorage = internal::readRealFilterVec(opts[0], "dwt2", "numkit:dwt2:filt",
                                                "dwt2: filter coefficients must be real numeric");
        if (loStorage.size() < 2u || hiStorage.size() != loStorage.size()) {
            throw Error("dwt2: filter length < 2 or Lo_D/Hi_D mismatch",
                        0, 0, "dwt2", "", "numkit:dwt2:filt");
        }
    }
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    if (rows == 0u || cols == 0u) {
        fillOutputs(outs, 4u, [&](keel::usize) { return Value::matrix(0u, 0u, ValueType::DOUBLE, mr); });
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::wavelet::dwt2(coerce::viewMatDouble(x, scratch), loStorage.as_ref(), hiStorage.as_ref(), mode, mr);
    if (!res.is_ok()) {
        throw Error("dwt2: failed to compute 2-D DWT", 0, 0, "dwt2", "", "numkit:dwt2:failed");
    }
    const keel::ArrayRef<keel::f64> bands[4] = {
        res->ca.as_ref(), res->ch.as_ref(), res->cv.as_ref(), res->cd.as_ref()
    };
    fillOutputs(outs, 4u, [&](keel::usize idx) {
        return internal::matFromReal(bands[idx], res->rows, res->cols, ValueType::DOUBLE, mr);
    });
}

Value idwt2(const Value &ca,
            const Value &ch,
            const Value &cv,
            const Value &cd,
            const Value &wnameOrLo,
            const Value &opt1,
            const Value &opt2,
            const Value &opt3,
            const Value &opt4,
            keel::Allocator *mr)
{
    internal::requireWaveClass(ca, "idwt2", "cA", 1, internal::WvClasses::AnyNumeric, true);
    internal::requireWaveClass(ch, "idwt2", "cH", 2, internal::WvClasses::AnyNumeric, true);
    internal::requireWaveClass(cv, "idwt2", "cV", 3, internal::WvClasses::AnyNumeric, true);
    internal::requireWaveClass(cd, "idwt2", "cD", 4, internal::WvClasses::AnyNumeric, true);

    Value optBuf[4];
    keel::usize nOpts = 0u;
    if (!opt1.isUnset()) optBuf[nOpts++] = opt1;
    if (!opt2.isUnset()) optBuf[nOpts++] = opt2;
    if (!opt3.isUnset()) optBuf[nOpts++] = opt3;
    if (!opt4.isUnset()) optBuf[nOpts++] = opt4;

    keel::Array<keel::f64> loStorage(mr);
    keel::Array<keel::f64> hiStorage(mr);
    keel::usize nextIdx = 0u;
    if (wnameOrLo.isText()) {
        auto fb = internal::lookupFilterBank(wnameOrLo.toString(), mr);
        loStorage = keel::move(fb.lo_r);
        hiStorage = keel::move(fb.hi_r);
    } else {
        if (nOpts == 0u || optBuf[0].isText()) {
            throw Error("idwt2: custom-filter form requires (cA, cH, cV, cD, Lo_R, Hi_R)",
                        0, 0, "idwt2", "", "numkit:idwt2:nargin");
        }
        loStorage = internal::readRealFilterVec(wnameOrLo, "idwt2", "numkit:idwt2:filt",
                                                "idwt2: filter coefficients must be real numeric");
        hiStorage = internal::readRealFilterVec(optBuf[0], "idwt2", "numkit:idwt2:filt",
                                                "idwt2: filter coefficients must be real numeric");
        if (loStorage.size() < 2u || hiStorage.size() != loStorage.size()) {
            throw Error("idwt2: filter length < 2 or Lo_R/Hi_R mismatch",
                        0, 0, "idwt2", "", "numkit:idwt2:filt");
        }
        nextIdx = 1u;
    }

    keel::i64 outRows = -1;
    keel::i64 outCols = -1;
    if (nextIdx < nOpts && !optBuf[nextIdx].isText()) {
        parseSizArg(optBuf[nextIdx], outRows, outCols);
        ++nextIdx;
    }
    const auto optsTail = keel::ArrayRef<Value>(optBuf + nextIdx, nOpts - nextIdx);
    const stem::wavelet::ExtendMode mode = (optsTail.size() == 1u && optsTail[0].isText())
        ? stem::wavelet::ExtendMode::Sym
        : internal::parseModeOpt("idwt2", optsTail, 6u + nextIdx);

    auto firstNonEmpty = [&]() -> const Value & {
        if (!ca.isEmpty()) return ca;
        if (!ch.isEmpty()) return ch;
        if (!cv.isEmpty()) return cv;
        return cd;
    };
    const Value &ref = firstNonEmpty();
    if (ref.isEmpty()) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    const keel::usize rows = ref.dims().rows();
    const keel::usize cols = ref.dims().cols();
    auto dimOk = [rows, cols](const Value &v) {
        return v.isEmpty() || (v.dims().rows() == rows && v.dims().cols() == cols);
    };
    if (!dimOk(ca) || !dimOk(ch) || !dimOk(cv) || !dimOk(cd)) {
        throw Error("idwt2: cA, cH, cV and cD must have matching sizes.",
                    0, 0, "idwt2", "", "numkit:idwt2:size");
    }

    const keel::usize lf = loStorage.size();
    auto natLen = [lf, mode](keel::usize la) {
        if (mode == stem::wavelet::ExtendMode::Per) return 2u * la;
        const keel::usize sx = 2u * la + lf - 2u;
        const keel::i64 want = keel::as<keel::i64>(2u * la) - keel::as<keel::i64>(lf) + 2;
        return (want < 0 || keel::as<keel::usize>(want) >= sx) ? sx : keel::as<keel::usize>(want);
    };
    const keel::usize natR = natLen(rows);
    const keel::usize natC = natLen(cols);
    if ((outRows >= 0 && keel::as<keel::usize>(outRows) > natR) ||
        (outCols >= 0 && keel::as<keel::usize>(outCols) > natC)) {
        throw Error(keel::format("idwt2: SIZ exceeds the natural reconstruction size {}x{}.", natR, natC),
                    0, 0, "idwt2", "", "numkit:idwt2:size");
    }

    const bool anyCplx = ca.isComplex() || ch.isComplex() || cv.isComplex() || cd.isComplex();
    const bool anySingle = (ca.type() == ValueType::SINGLE) || (ch.type() == ValueType::SINGLE) ||
                           (cv.type() == ValueType::SINGLE) || (cd.type() == ValueType::SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (anyCplx) {
        auto bandC = [&](const Value &v) {
            return v.isEmpty() ? keel::MatRef<keel::c64>() : coerce::viewMatComplex(v, scratch);
        };
        auto res = stem::wavelet::idwt2(
            bandC(ca), bandC(ch), bandC(cv), bandC(cd),
            loStorage.as_ref(), hiStorage.as_ref(), outRows, outCols, mode, mr);
        if (!res.is_ok()) {
            throw Error("idwt2: failed to reconstruct 2-D DWT", 0, 0, "idwt2", "", "numkit:idwt2:size");
        }
        return fromBuffer(Dims(res->rows, res->cols), res->data.as_ref(), ValueType::COMPLEX, mr);
    }

    auto bandD = [&](const Value &v) {
        return v.isEmpty() ? keel::MatRef<keel::f64>() : coerce::viewMatDouble(v, scratch);
    };
    auto res = stem::wavelet::idwt2(
        bandD(ca), bandD(ch), bandD(cv), bandD(cd),
        loStorage.as_ref(), hiStorage.as_ref(), outRows, outCols, mode, mr);
    if (!res.is_ok()) {
        throw Error("idwt2: failed to reconstruct 2-D DWT", 0, 0, "idwt2", "", "numkit:idwt2:size");
    }
    return internal::matFromReal(res->out.as_ref(), res->rows, res->cols,
                                 anySingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
}

void wavedec2(const Value &x,
              const Value &n,
              const Value &wnameOrLo,
              const Value &hiDVal,
              keel::MutArrayRef<Value> outs,
              keel::Allocator *mr)
{
    const keel::i32 level = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(n, 2, "level", "wavedec2"), 2, "level", "wavedec2");
    keel::Array<keel::f64> loStorage(mr);
    keel::Array<keel::f64> hiStorage(mr);
    if (wnameOrLo.isText()) {
        if (!hiDVal.isUnset()) argcheck::checkNargin(4u, 3u, 3u, "wavedec2");
        auto fb = internal::lookupFilterBank(wnameOrLo.toString(), mr);
        loStorage = keel::move(fb.lo_d);
        hiStorage = keel::move(fb.hi_d);
    } else {
        if (hiDVal.isUnset()) {
            throw Error("wavedec2: custom-filter form requires (X, n, Lo_D, Hi_D)",
                        0, 0, "wavedec2", "", "numkit:wavedec2:nargin");
        }
        loStorage = internal::readRealFilterVec(wnameOrLo, "wavedec2", "numkit:wavedec2:filt",
                                                "wavedec2: filter coefficients must be real numeric");
        hiStorage = internal::readRealFilterVec(hiDVal, "wavedec2", "numkit:wavedec2:filt",
                                                "wavedec2: filter coefficients must be real numeric");
        if (loStorage.size() < 2u || hiStorage.size() != loStorage.size()) {
            throw Error("wavedec2: filter length < 2 or Lo_D/Hi_D mismatch",
                        0, 0, "wavedec2", "", "numkit:wavedec2:filt");
        }
    }
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    if (rows == 0u || cols == 0u) {
        const keel::usize r = keel::as<keel::usize>(level) + 2u;
        Value s = Value::matrix(r, 2u, ValueType::DOUBLE, mr);
        s.dataMut<keel::f64>()[r - 1u] = keel::as<keel::f64>(rows);
        s.dataMut<keel::f64>()[2u * r - 1u] = keel::as<keel::f64>(cols);
        fillOutputs(outs, 2u, [&](keel::usize idx) {
            return (idx == 0u) ? Value::matrix(1u, 0u, ValueType::DOUBLE, mr) : s;
        });
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto rRes = stem::wavelet::wavedec2(coerce::viewMatDouble(x, scratch), level,
                                        loStorage.as_ref(), hiStorage.as_ref(), mr);
    if (!rRes.is_ok()) {
        throw Error("wavedec2: failed to decompose 2-D signal",
                    0, 0, "wavedec2", "", "numkit:wavedec2:failed");
    }
    fillOutputs(outs, 2u, [&](keel::usize idx) {
        if (idx == 0u) return internal::rowFromReal(rRes->c.as_ref(), ValueType::DOUBLE, mr);
        const keel::usize r = rRes->s_rows.size();
        Value s = Value::matrix(r, 2u, ValueType::DOUBLE, mr);
        keel::discard(stem::wavelet::pack_bookkeeping_2d(
            rRes->s_rows.as_ref(), rRes->s_cols.as_ref(),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(s.dataMut<keel::f64>(), r * 2u), r, 2u)));
        return s;
    });
}

Value waverec2(const Value &c,
               const Value &s,
               const Value &wnameOrLo,
               const Value &hiRVal,
               keel::Allocator *mr)
{
    if (wnameOrLo.isText()) {
        if (!hiRVal.isUnset()) argcheck::checkNargin(4u, 3u, 3u, "waverec2");
        const auto fb = internal::lookupFilterBank(wnameOrLo.toString(), mr);
        return appcoef2WithFilters(c, s, fb.lo_r.as_ref(), fb.hi_r.as_ref(), 0, mr);
    }
    if (hiRVal.isUnset()) {
        throw Error("waverec2: custom-filter form requires (C, S, Lo_R, Hi_R)",
                    0, 0, "waverec2", "", "numkit:waverec2:nargin");
    }
    const auto loR = internal::readRealFilterVec(wnameOrLo, "waverec2", "numkit:waverec2:filt",
                                                 "waverec2: filter coefficients must be real numeric");
    const auto hiR = internal::readRealFilterVec(hiRVal, "waverec2", "numkit:waverec2:filt",
                                                 "waverec2: filter coefficients must be real numeric");
    return appcoef2WithFilters(c, s, loR.as_ref(), hiR.as_ref(), 0, mr);
}

Value appcoef2(const Value &c,
               const Value &s,
               const Value &wnameOrLo,
               const Value &arg4,
               const Value &arg5,
               keel::Allocator *mr)
{
    if (wnameOrLo.isText()) {
        if (!arg5.isUnset()) argcheck::checkNargin(5u, 3u, 4u, "appcoef2");
        keel::i32 level = -1;
        if (!arg4.isUnset() && !arg4.isEmpty() && !arg4.isText()) {
            const keel::i32 lv = argcheck::expectedInteger(
                argcheck::expectedReal(arg4, 4, "level", "appcoef2"), 4, "level", "appcoef2");
            argcheck::expectedNonNegative(keel::f64(lv), 4, "level", "appcoef2");
            level = lv;
        }
        const auto fb = internal::lookupFilterBank(wnameOrLo.toString(), mr);
        return appcoef2WithFilters(c, s, fb.lo_r.as_ref(), fb.hi_r.as_ref(), level, mr);
    }
    if (arg4.isUnset() || arg4.isText()) {
        throw Error("appcoef2: custom-filter form requires (C, S, Lo_R, Hi_R)",
                    0, 0, "appcoef2", "", "numkit:appcoef2:nargin");
    }
    keel::i32 level = -1;
    if (!arg5.isUnset() && !arg5.isEmpty() && !arg5.isText()) {
        const keel::i32 lv = argcheck::expectedInteger(
            argcheck::expectedReal(arg5, 5, "level", "appcoef2"), 5, "level", "appcoef2");
        argcheck::expectedNonNegative(keel::f64(lv), 5, "level", "appcoef2");
        level = lv;
    }
    const auto loR = internal::readRealFilterVec(wnameOrLo, "appcoef2", "numkit:appcoef2:filt",
                                                 "appcoef2: filter coefficients must be real numeric");
    const auto hiR = internal::readRealFilterVec(arg4, "appcoef2", "numkit:appcoef2:filt",
                                                 "appcoef2: filter coefficients must be real numeric");
    return appcoef2WithFilters(c, s, loR.as_ref(), hiR.as_ref(), level, mr);
}

void detcoef2(const Value &typeVal,
              const Value &c,
              const Value &s,
              const Value &levelVal,
              keel::MutArrayRef<Value> outs,
              keel::Allocator *mr)
{
    const keel::String type = internal::argString(typeVal);
    const keel::String lt = internal::lowerCopy(type);
    const keel::i32 level = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(levelVal, 4, "level", "detcoef2"), 4, "level", "detcoef2");

    internal::requireWaveClass(c, "detcoef2", "C", 2, internal::WvClasses::AnyNumeric, true);
    internal::requireWaveClass(s, "detcoef2", "S", 3, internal::WvClasses::AnyNumeric);
    const auto bk = internal::readBookkeeping2D(s, "detcoef2", "numkit:detcoef2:size", mr);

    if (lt == "c" || lt == "compact") {
        const auto sl = stem::wavelet::detcoef2_compact_slice(bk.rows.as_ref(), bk.cols.as_ref(), level);
        if (!sl.is_ok()) {
            throw Error("detcoef2: level out of range [1, N]", 0, 0, "detcoef2", "", "numkit:detcoef2:level");
        }
        const keel::usize need = sl->offset + sl->cols;
        if (need > c.numel()) {
            throw Error(keel::format("detcoef2: C is too short for the sizes in S (needed {} elements, got {}).",
                                     need, c.numel()),
                        0, 0, "detcoef2", "", "numkit:detcoef2:size");
        }
        if (!outs.empty()) outs[0] = internal::sliceContiguous(c, sl->offset, sl->rows, sl->cols, mr);
        return;
    }

    if (lt == "all") {
        const stem::wavelet::Detail2D kinds[3] = {
            stem::wavelet::Detail2D::Horizontal,
            stem::wavelet::Detail2D::Vertical,
            stem::wavelet::Detail2D::Diagonal,
        };
        fillOutputs(outs, 3u, [&](keel::usize idx) {
            return detcoef2Extract(kinds[idx], c, bk, level, mr);
        });
        return;
    }

    stem::wavelet::Detail2D kind = stem::wavelet::Detail2D::Horizontal;
    if (lt == "h")      kind = stem::wavelet::Detail2D::Horizontal;
    else if (lt == "v") kind = stem::wavelet::Detail2D::Vertical;
    else if (lt == "d") kind = stem::wavelet::Detail2D::Diagonal;
    else {
        throw Error(keel::format("detcoef2: type must be 'h', 'v', 'd', 'c' or 'all' (got '{}')", type),
                    0, 0, "detcoef2", "", "numkit:detcoef2:type");
    }
    if (!outs.empty()) outs[0] = detcoef2Extract(kind, c, bk, level, mr);
}

} // namespace numkit::wavelet
