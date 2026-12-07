// 2-D separable DWT/IDWT and multilevel 2-D transforms.

#include "wavelet_internal.hpp"

namespace numkit::wavelet {

namespace {

void parseSizArg(const Value &siz,
                 keel::i64 &outRows,
                 keel::i64 &outCols)
{
    outRows = -1;
    outCols = -1;
    if (siz.isUnset() || siz.isEmpty() || siz.isChar() || siz.isString()) return;
    if (siz.type() == ValueType::COMPLEX) {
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
    const auto sv = siz.viewDouble(scratch);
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

Value appcoef2Impl(const Value &c,
                   const Value &s,
                   const Value &wnameVal,
                   keel::i32 level,
                   keel::Allocator *mr)
{
    const auto bk = internal::readBookkeeping2D(s, "appcoef2", "numkit:appcoef2:size", mr);
    const keel::i32 nMax = keel::as<keel::i32>(bk.rows.size()) - 2;
    const keel::i32 target = (level < 0) ? nMax : level;
    if (target < 0 || target > nMax) {
        throw Error("appcoef2: level out of range [0, N]", 0, 0, "appcoef2", "", "numkit:appcoef2:level");
    }
    const auto fb = internal::lookupFilterBank(internal::argString(wnameVal), mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto rRes = stem::wavelet::appcoef2(c.viewDouble(scratch), bk.rows.as_ref(), bk.cols.as_ref(), fb, target, mr);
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
          const Value &wname,
          keel::MutArrayRef<Value> outs,
          keel::Allocator *mr)
{
    const auto fb = internal::lookupFilterBank(internal::argString(wname), mr);
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    if (rows == 0u || cols == 0u) {
        Value::fillOutputs(outs, 4u, [&](keel::usize) { return Value::matrix(0u, 0u, ValueType::DOUBLE, mr); });
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::wavelet::dwt2(x.viewMatDouble(scratch), fb, mr);
    if (!res.is_ok()) {
        throw Error("dwt2: failed to compute 2-D DWT", 0, 0, "dwt2", "", "numkit:dwt2:failed");
    }
    const keel::ArrayRef<keel::f64> bands[4] = {
        res->ca.as_ref(), res->ch.as_ref(), res->cv.as_ref(), res->cd.as_ref()
    };
    Value::fillOutputs(outs, 4u, [&](keel::usize idx) {
        return internal::matFromReal(bands[idx], res->rows, res->cols, ValueType::DOUBLE, mr);
    });
}

Value idwt2(const Value &ca,
            const Value &ch,
            const Value &cv,
            const Value &cd,
            const Value &wname,
            const Value &siz,
            keel::Allocator *mr)
{
    internal::requireWaveClass(ca, "idwt2", "cA", 1, internal::WvClasses::AnyNumeric, true);
    internal::requireWaveClass(ch, "idwt2", "cH", 2, internal::WvClasses::AnyNumeric, true);
    internal::requireWaveClass(cv, "idwt2", "cV", 3, internal::WvClasses::AnyNumeric, true);
    internal::requireWaveClass(cd, "idwt2", "cD", 4, internal::WvClasses::AnyNumeric, true);

    const keel::usize rows = ca.dims().rows();
    const keel::usize cols = ca.dims().cols();
    if (ch.dims().rows() != rows || ch.dims().cols() != cols ||
        cv.dims().rows() != rows || cv.dims().cols() != cols ||
        cd.dims().rows() != rows || cd.dims().cols() != cols) {
        throw Error("idwt2: cA, cH, cV and cD must have matching sizes.",
                    0, 0, "idwt2", "", "numkit:idwt2:size");
    }
    const keel::String wn = internal::argString(wname);

    keel::i64 outRows = -1;
    keel::i64 outCols = -1;
    parseSizArg(siz, outRows, outCols);

    if (rows == 0u || cols == 0u) return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);

    const auto fb = internal::lookupFilterBank(wn, mr);
    const keel::usize lf = fb.lo_r.size();
    auto natLen = [lf](keel::usize la) {
        const keel::usize sx = 2u * la + lf - 2u;
        const keel::i64 want = keel::as<keel::i64>(2u * la) - keel::as<keel::i64>(lf) + 2;
        return (want < 0 || keel::as<keel::usize>(want) >= sx) ? sx : keel::as<keel::usize>(want);
    };
    const keel::usize natR = natLen(rows);
    const keel::usize natC = natLen(cols);
    if ((outRows >= 0 && keel::as<keel::usize>(outRows) > natR) ||
        (outCols >= 0 && keel::as<keel::usize>(outCols) > natC)) {
        throw Error(keel::format("idwt2: input 6 (SIZ) exceeds the natural reconstruction size {}x{}.",
                                 natR, natC),
                    0, 0, "idwt2", "", "numkit:idwt2:size");
    }

    const bool anyCplx = ca.isComplex() || ch.isComplex() || cv.isComplex() || cd.isComplex();
    const bool anySingle = (ca.type() == ValueType::SINGLE) || (ch.type() == ValueType::SINGLE) ||
                           (cv.type() == ValueType::SINGLE) || (cd.type() == ValueType::SINGLE);
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (anyCplx) {
        auto res = stem::wavelet::idwt2(
            ca.viewMatComplex(scratch), ch.viewMatComplex(scratch),
            cv.viewMatComplex(scratch), cd.viewMatComplex(scratch),
            fb, outRows, outCols, mr);
        if (!res.is_ok()) {
            throw Error("idwt2: failed to reconstruct 2-D DWT", 0, 0, "idwt2", "", "numkit:idwt2:size");
        }
        return Value::fromBuffer(Dims(res->rows, res->cols), res->data.as_ref(), ValueType::COMPLEX, mr);
    }

    auto res = stem::wavelet::idwt2(
        ca.viewMatDouble(scratch), ch.viewMatDouble(scratch),
        cv.viewMatDouble(scratch), cd.viewMatDouble(scratch),
        fb, outRows, outCols, mr);
    if (!res.is_ok()) {
        throw Error("idwt2: failed to reconstruct 2-D DWT", 0, 0, "idwt2", "", "numkit:idwt2:size");
    }
    return internal::matFromReal(res->out.as_ref(), res->rows, res->cols,
                                 anySingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
}

void wavedec2(const Value &x,
              const Value &n,
              const Value &wname,
              keel::MutArrayRef<Value> outs,
              keel::Allocator *mr)
{
    const keel::i32 level = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(n, 2, "level", "wavedec2"), 2, "level", "wavedec2");
    const auto fb = internal::lookupFilterBank(internal::argString(wname), mr);
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    if (rows == 0u || cols == 0u) {
        const keel::usize r = keel::as<keel::usize>(level) + 2u;
        Value s = Value::matrix(r, 2u, ValueType::DOUBLE, mr);
        s.doubleDataMut()[r - 1u] = keel::as<keel::f64>(rows);
        s.doubleDataMut()[2u * r - 1u] = keel::as<keel::f64>(cols);
        Value::fillOutputs(outs, 2u, [&](keel::usize idx) {
            return (idx == 0u) ? Value::matrix(1u, 0u, ValueType::DOUBLE, mr) : s;
        });
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto rRes = stem::wavelet::wavedec2(x.viewMatDouble(scratch), level, fb, mr);
    if (!rRes.is_ok()) {
        throw Error("wavedec2: failed to decompose 2-D signal",
                    0, 0, "wavedec2", "", "numkit:wavedec2:failed");
    }
    Value::fillOutputs(outs, 2u, [&](keel::usize idx) {
        if (idx == 0u) return internal::rowFromReal(rRes->c.as_ref(), ValueType::DOUBLE, mr);
        const keel::usize r = rRes->s_rows.size();
        Value s = Value::matrix(r, 2u, ValueType::DOUBLE, mr);
        (void)stem::wavelet::pack_bookkeeping_2d(
            rRes->s_rows.as_ref(), rRes->s_cols.as_ref(),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(s.doubleDataMut(), r * 2u), r, 2u));
        return s;
    });
}

Value waverec2(const Value &c, const Value &s, const Value &wname, keel::Allocator *mr)
{
    return appcoef2Impl(c, s, wname, 0, mr);
}

Value appcoef2(const Value &c,
               const Value &s,
               const Value &wname,
               const Value &levelVal,
               keel::Allocator *mr)
{
    keel::i32 level = -1;
    if (!levelVal.isUnset() && !levelVal.isEmpty() &&
        !(levelVal.isChar() || levelVal.isString())) {
        level = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(levelVal, 4, "level", "appcoef2"), 4, "level", "appcoef2");
    }
    return appcoef2Impl(c, s, wname, level, mr);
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

    if (lt == "all") {
        const stem::wavelet::Detail2D kinds[3] = {
            stem::wavelet::Detail2D::Horizontal,
            stem::wavelet::Detail2D::Vertical,
            stem::wavelet::Detail2D::Diagonal,
        };
        Value::fillOutputs(outs, 3u, [&](keel::usize idx) {
            return detcoef2Extract(kinds[idx], c, bk, level, mr);
        });
        return;
    }

    stem::wavelet::Detail2D kind = stem::wavelet::Detail2D::Horizontal;
    if (lt == "h")      kind = stem::wavelet::Detail2D::Horizontal;
    else if (lt == "v") kind = stem::wavelet::Detail2D::Vertical;
    else if (lt == "d") kind = stem::wavelet::Detail2D::Diagonal;
    else {
        throw Error(keel::format("detcoef2: type must be 'h', 'v' or 'd' (got '{}')", type),
                    0, 0, "detcoef2", "", "numkit:detcoef2:type");
    }
    if (!outs.empty()) outs[0] = detcoef2Extract(kind, c, bk, level, mr);
}

} // namespace numkit::wavelet
