// 1-D DWT, IDWT, and multilevel 1-D decomposition/reconstruction.

#include "wavelet_internal.hpp"
#include <numkit/value/datatypes.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::wavelet {

namespace {

void dwtWithFilters(const Value &x,
                    keel::ArrayRef<keel::f64> loD,
                    keel::ArrayRef<keel::f64> hiD,
                    stem::wavelet::ExtendMode mode,
                    keel::MutArrayRef<Value> outs,
                    keel::Allocator *mr)
{
    if (loD.size() < 2u || hiD.size() != loD.size()) {
        throw Error("dwt: filter length < 2 or Lo_D/Hi_D length mismatch",
                    0, 0, "dwt", "", "numkit:dwt:filt");
    }
    const bool isCol = internal::isColVec(x);
    if (x.numel() == 0u) {
        const keel::usize er = isCol ? 0u : 1u;
        const keel::usize ec = isCol ? 1u : 0u;
        fillOutputs(outs, 2u, [&](keel::usize) { return Value::matrix(er, ec, ValueType::DOUBLE, mr); });
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::wavelet::dwt(coerce::viewDouble(x, scratch), loD, hiD, mode, mr);
    if (!res.is_ok()) {
        throw Error("dwt: filter length < 2 or Lo_D/Hi_D length mismatch",
                    0, 0, "dwt", "", "numkit:dwt:filt");
    }
    fillOutputs(outs, 2u, [&](keel::usize idx) {
        return internal::vecFromReal(idx == 0u ? res->ca.as_ref() : res->cd.as_ref(),
                                     isCol, ValueType::DOUBLE, mr);
    });
}

Value idwtWithFilters(const Value &ca,
                      const Value &cd,
                      keel::ArrayRef<keel::f64> loR,
                      keel::ArrayRef<keel::f64> hiR,
                      keel::i64 len,
                      stem::wavelet::ExtendMode mode,
                      keel::Allocator *mr)
{
    if (loR.size() < 2u || hiR.size() != loR.size()) {
        throw Error("idwt: filter length < 2 or Lo_R/Hi_R length mismatch",
                    0, 0, "idwt", "", "numkit:idwt:filt");
    }
    const bool wantSingle = (ca.type() == ValueType::SINGLE || cd.type() == ValueType::SINGLE);
    const ValueType outType = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    const bool isCol = !ca.isEmpty() ? internal::isColVec(ca) : internal::isColVec(cd);
    if (ca.numel() == 0u && cd.numel() == 0u) {
        return Value::matrix(isCol ? 0u : 1u, isCol ? 1u : 0u, outType, mr);
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::wavelet::idwt(coerce::viewDouble(ca, scratch), coerce::viewDouble(cd, scratch), loR, hiR, len, mode, mr);
    if (!res.is_ok()) {
        throw Error("idwt: incompatible cA and cD lengths", 0, 0, "idwt", "", "numkit:idwt:size");
    }
    return internal::vecFromReal(res->as_ref(), isCol, outType, mr);
}

Value appcoefWithFilters(const Value &c,
                         const Value &l,
                         keel::ArrayRef<keel::f64> loR,
                         keel::ArrayRef<keel::f64> hiR,
                         keel::i32 level,
                         stem::wavelet::ExtendMode mode,
                         keel::Allocator *mr)
{
    if (l.numel() < 3u) {
        throw Error("appcoef: L too short", 0, 0, "appcoef", "", "numkit:appcoef:size");
    }
    const keel::i32 nMax = keel::as<keel::i32>(l.numel()) - 2;
    const keel::i32 target = (level < 0) ? nMax : level;
    if (target < 0 || target > nMax) {
        throw Error("appcoef: level out of range", 0, 0, "appcoef", "", "numkit:appcoef:level");
    }
    const bool isCol = internal::isColVec(c);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto lv = internal::readBookkeeping1D(l, "appcoef", "numkit:appcoef:bounds", mr);
    auto res = stem::wavelet::appcoef(coerce::viewDouble(c, scratch), lv.as_ref(), loR, hiR, target, mode, mr);
    if (!res.is_ok()) {
        throw Error("appcoef: C/L bounds", 0, 0, "appcoef", "", "numkit:appcoef:bounds");
    }
    return internal::vecFromReal(res->as_ref(), isCol, ValueType::DOUBLE, mr);
}

Value detcoefSingle(const Value &c, const Value &l, keel::i32 level, bool isCol, keel::Allocator *mr)
{
    if (l.numel() < 3u) {
        throw Error("detcoef: L too short", 0, 0, "detcoef", "", "numkit:detcoef:size");
    }
    const keel::i32 nMax = keel::as<keel::i32>(l.numel()) - 2;
    if (level < 1 || level > nMax) {
        throw Error("detcoef: level out of range [1, N]", 0, 0, "detcoef", "", "numkit:detcoef:level");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto lv = internal::readBookkeeping1D(l, "detcoef", "numkit:detcoef:bounds", mr);
    auto res = stem::wavelet::detcoef(coerce::viewDouble(c, scratch), lv.as_ref(), level - 1, mr);
    if (!res.is_ok()) {
        throw Error("detcoef: C/L bounds", 0, 0, "detcoef", "", "numkit:detcoef:bounds");
    }
    return internal::vecFromReal(res->as_ref(), isCol, ValueType::DOUBLE, mr);
}

keel::i32 parseOptionalLength(keel::ArrayRef<Value> opts,
                              keel::usize idx,
                              keel::usize &nextIdx)
{
    nextIdx = idx;
    if (idx < opts.size() && opts[idx].numel() == 1u &&
        !(opts[idx].isText())) {
        nextIdx = idx + 1u;
        return keel::as<keel::i32>(opts[idx].toScalar());
    }
    return -1;
}

keel::i32 parseWrcoefLevel(const Value &v)
{
    if (v.isUnset() || v.isEmpty()) return -1;
    const keel::f64 nd = v.toScalar();
    if (nd < 0.0 || nd != keel::floor(nd)) {
        throw Error("wrcoef: level n must be a non-negative integer",
                    0, 0, "wrcoef", "", "numkit:wrcoef:level");
    }
    return keel::as<keel::i32>(nd);
}

} // namespace

void dwt(const Value &x,
         const Value &wnameOrLo,
         keel::ArrayRef<Value> opts,
         keel::MutArrayRef<Value> outs,
         keel::Allocator *mr)
{
    argcheck::checkNargin(2u + opts.size(), 2u, 5u, "dwt");
    if (wnameOrLo.isText()) {
        const auto mode = internal::parseModeOpt("dwt", opts, 3u);
        const auto fb = internal::lookupFilterBank(wnameOrLo.toString(), mr);
        dwtWithFilters(x, fb.lo_d.as_ref(), fb.hi_d.as_ref(), mode, outs, mr);
        return;
    }
    if (opts.empty() || opts[0].isText()) {
        throw Error("dwt: custom-filter form requires (x, Lo_D, Hi_D)",
                    0, 0, "dwt", "", "numkit:dwt:nargin");
    }
    const auto mode = internal::parseModeOpt("dwt", opts.slice(1u), 4u);
    const keel::Array<keel::f64> loD = coerce::toDoubleArray(wnameOrLo, mr);
    const keel::Array<keel::f64> hiD = coerce::toDoubleArray(opts[0], mr);
    dwtWithFilters(x, loD.as_ref(), hiD.as_ref(), mode, outs, mr);
}

Value idwt(const Value &ca,
           const Value &cd,
           const Value &wnameOrLo,
           keel::ArrayRef<Value> opts,
           keel::Allocator *mr)
{
    argcheck::checkNargin(3u + opts.size(), 3u, 7u, "idwt");
    keel::usize modeStart = 0u;
    if (wnameOrLo.isText()) {
        const keel::i64 len = parseOptionalLength(opts, 0u, modeStart);
        const auto mode = internal::parseModeOpt("idwt", opts.slice(modeStart), 4u + modeStart);
        const auto fb = internal::lookupFilterBank(wnameOrLo.toString(), mr);
        return idwtWithFilters(ca, cd, fb.lo_r.as_ref(), fb.hi_r.as_ref(), len, mode, mr);
    }
    if (opts.empty() || opts[0].isText()) {
        throw Error("idwt: custom-filter form requires (cA, cD, Lo_R, Hi_R)",
                    0, 0, "idwt", "", "numkit:idwt:nargin");
    }
    const keel::i64 len = parseOptionalLength(opts, 1u, modeStart);
    const auto mode = internal::parseModeOpt("idwt", opts.slice(modeStart), 4u + modeStart);
    const keel::Array<keel::f64> loR = coerce::toDoubleArray(wnameOrLo, mr);
    const keel::Array<keel::f64> hiR = coerce::toDoubleArray(opts[0], mr);
    return idwtWithFilters(ca, cd, loR.as_ref(), hiR.as_ref(), len, mode, mr);
}

void wavedec(const Value &x,
             const Value &n,
             const Value &wnameOrLo,
             const Value &hiDVal,
             keel::MutArrayRef<Value> outs,
             keel::Allocator *mr)
{
    const keel::i32 level = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(n, 2, "level", "wavedec"), 2, "level", "wavedec");
    keel::Array<keel::f64> loStorage(mr);
    keel::Array<keel::f64> hiStorage(mr);
    if (wnameOrLo.isText()) {
        if (!hiDVal.isUnset()) argcheck::checkNargin(4u, 3u, 3u, "wavedec");
        auto fb = internal::lookupFilterBank(wnameOrLo.toString(), mr);
        loStorage = keel::move(fb.lo_d);
        hiStorage = keel::move(fb.hi_d);
    } else {
        if (hiDVal.isUnset()) {
            throw Error("wavedec: custom-filter form requires (x, n, Lo_D, Hi_D)",
                        0, 0, "wavedec", "", "numkit:wavedec:nargin");
        }
        loStorage = internal::readRealFilterVec(
            wnameOrLo, "wavedec", "numkit:wavedec:inputType", "wavedec: filter must be real numeric");
        hiStorage = internal::readRealFilterVec(
            hiDVal, "wavedec", "numkit:wavedec:inputType", "wavedec: filter must be real numeric");
        if (loStorage.size() < 2u || hiStorage.size() != loStorage.size()) {
            throw Error("wavedec: filter length < 2 or Lo_D/Hi_D mismatch",
                        0, 0, "wavedec", "", "numkit:wavedec:filt");
        }
    }
    const bool isCol = internal::isColVec(x);
    const keel::usize lenX = x.numel();
    if (lenX == 0u) {
        const keel::usize lLen = keel::as<keel::usize>(level) + 2u;
        fillOutputs(outs, 2u, [&](keel::usize idx) {
            if (idx == 0u) return Value::matrix(isCol ? 0u : 1u, isCol ? 1u : 0u, ValueType::DOUBLE, mr);
            return Value::matrix(isCol ? lLen : 1u, isCol ? 1u : lLen, ValueType::DOUBLE, mr);
        });
        return;
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::wavelet::wavedec(coerce::viewDouble(x, scratch), level, loStorage.as_ref(), hiStorage.as_ref(), mr);
    if (!res.is_ok()) {
        throw Error("wavedec: failed to decompose signal", 0, 0, "wavedec", "", "numkit:wavedec:failed");
    }
    fillOutputs(outs, 2u, [&](keel::usize idx) {
        if (idx == 0u) return internal::vecFromReal(res->c.as_ref(), isCol, ValueType::DOUBLE, mr);
        return fromVector(res->l.as_ref(), /*asRow=*/!isCol, ValueType::DOUBLE, mr);
    });
}

Value waverec(const Value &c,
              const Value &l,
              const Value &wnameOrLo,
              const Value &hiRVal,
              keel::Allocator *mr)
{
    if (l.numel() < 3u) {
        throw Error("waverec: L must have at least 3 entries", 0, 0, "waverec", "", "numkit:waverec:size");
    }
    const auto lv = internal::readBookkeeping1D(l, "waverec", "numkit:waverec:bounds", mr);
    const keel::usize needed = stem::wavelet::bookkeeping_1d_needed(lv.as_ref());
    if (needed > c.numel()) {
        throw Error("waverec: C/L mismatch", 0, 0, "waverec", "", "numkit:waverec:bounds");
    }
    keel::Array<keel::f64> loStorage(mr);
    keel::Array<keel::f64> hiStorage(mr);
    if (wnameOrLo.isText()) {
        if (!hiRVal.isUnset()) argcheck::checkNargin(4u, 3u, 3u, "waverec");
        auto fb = internal::lookupFilterBank(wnameOrLo.toString(), mr);
        loStorage = keel::move(fb.lo_r);
        hiStorage = keel::move(fb.hi_r);
    } else {
        if (hiRVal.isUnset()) {
            throw Error("waverec: custom-filter form requires (C, L, Lo_R, Hi_R)",
                        0, 0, "waverec", "", "numkit:waverec:nargin");
        }
        loStorage = internal::readRealFilterVec(
            wnameOrLo, "waverec", "numkit:waverec:inputType", "waverec: filter must be real numeric");
        hiStorage = internal::readRealFilterVec(
            hiRVal, "waverec", "numkit:waverec:inputType", "waverec: filter must be real numeric");
        if (loStorage.size() < 2u || hiStorage.size() != loStorage.size()) {
            throw Error("waverec: filter length < 2 or Lo_R/Hi_R mismatch",
                        0, 0, "waverec", "", "numkit:waverec:filt");
        }
    }
    const bool isCol = internal::isColVec(c);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::wavelet::waverec(coerce::viewDouble(c, scratch), lv.as_ref(), loStorage.as_ref(), hiStorage.as_ref(), mr);
    if (!res.is_ok()) {
        throw Error("waverec: C/L mismatch", 0, 0, "waverec", "", "numkit:waverec:bounds");
    }
    return internal::vecFromReal(res->as_ref(), isCol, ValueType::DOUBLE, mr);
}

Value appcoef(const Value &c,
              const Value &l,
              const Value &wnameOrLo,
              keel::ArrayRef<Value> opts,
              keel::Allocator *mr)
{
    argcheck::checkNargin(3u + opts.size(), 3u, 7u, "appcoef");
    keel::i32 level = -1;
    keel::usize modeStart = 0u;
    if (wnameOrLo.isText()) {
        if (!opts.empty() && !opts[0].isEmpty() && opts[0].numel() == 1u &&
            !(opts[0].isText())) {
            level = argcheck::expectedInteger(
                argcheck::expectedReal(opts[0], 4, "N", "appcoef"), 4, "N", "appcoef");
            modeStart = 1u;
        }
        const auto mode = internal::parseModeOpt("appcoef", opts.slice(modeStart), 4u + modeStart);
        const auto fb = internal::lookupFilterBank(wnameOrLo.toString(), mr);
        return appcoefWithFilters(c, l, fb.lo_r.as_ref(), fb.hi_r.as_ref(), level, mode, mr);
    }
    if (opts.empty() || opts[0].isText()) {
        throw Error("appcoef: custom-filter form requires (C, L, Lo_R, Hi_R)",
                    0, 0, "appcoef", "", "numkit:appcoef:nargin");
    }
    modeStart = 1u;
    if (opts.size() >= 2u && !opts[1].isEmpty() && opts[1].numel() == 1u &&
        !(opts[1].isText())) {
        level = argcheck::expectedInteger(
            argcheck::expectedReal(opts[1], 5, "N", "appcoef"), 5, "N", "appcoef");
        modeStart = 2u;
    }
    const auto mode = internal::parseModeOpt("appcoef", opts.slice(modeStart), 4u + modeStart);
    const auto loR = internal::readRealFilterVec(
        wnameOrLo, "appcoef", "numkit:appcoef:inputType", "appcoef: filter coefficients must be real numeric");
    const auto hiR = internal::readRealFilterVec(
        opts[0], "appcoef", "numkit:appcoef:inputType", "appcoef: filter coefficients must be real numeric");
    return appcoefWithFilters(c, l, loR.as_ref(), hiR.as_ref(), level, mode, mr);
}

void detcoef(const Value &c,
             const Value &l,
             const Value &levels,
             const Value &flag,
             keel::MutArrayRef<Value> outs,
             keel::Allocator *mr)
{
    const bool isCol = internal::isColVec(c);
    if (levels.isUnset()) {
        const keel::i64 maxLev = keel::as<keel::i64>(l.numel()) - 2;
        if (maxLev < 1) {
            throw Error("detcoef: L is too short to infer a default level",
                        0, 0, "detcoef", "", "numkit:detcoef:size");
        }
        if (!outs.empty()) outs[0] = detcoefSingle(c, l, keel::as<keel::i32>(maxLev), isCol, mr);
        return;
    }

    const bool hasCellsFlag = !flag.isUnset() && (flag.isText()) &&
                              internal::lowerCopy(flag.toString()) == "cells";
    if (hasCellsFlag) {
        if ((!levels.isNumeric() && !levels.isLogical()) || levels.isComplex()) {
            throw Error("detcoef: levels must be real numeric integers",
                        0, 0, "detcoef", "", "numkit:detcoef:level");
        }
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto lv = coerce::viewDouble(levels, scratch);
        if (!outs.empty()) {
            outs[0] = cells::fromGrid(1u, lv.size(), mr, [&](keel::usize, keel::usize col) {
                const keel::i32 lev = argcheck::expectedPositiveInteger(lv[col], 3, "level", "detcoef");
                return detcoefSingle(c, l, lev, isCol, mr);
            });
        }
        return;
    }

    if (levels.isText()) {
        const keel::String orig = levels.toString();
        if (internal::lowerCopy(orig) != "cells") {
            throw Error(keel::format("detcoef: unknown option '{}'", orig),
                        0, 0, "detcoef", "", "numkit:detcoef:opt");
        }
        const keel::i64 maxLev = keel::as<keel::i64>(l.numel()) - 2;
        const keel::usize nCols = keel::as<keel::usize>(keel::max<keel::i64>(0, maxLev));
        if (!outs.empty()) {
            outs[0] = cells::fromGrid(1u, nCols, mr, [&](keel::usize, keel::usize col) {
                return detcoefSingle(c, l, keel::as<keel::i32>(col + 1u), isCol, mr);
            });
        }
        return;
    }

    if (levels.numel() == 1u) {
        const keel::i32 lev = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(levels, 3, "level", "detcoef"), 3, "level", "detcoef");
        if (!outs.empty()) outs[0] = detcoefSingle(c, l, lev, isCol, mr);
        return;
    }

    if ((!levels.isNumeric() && !levels.isLogical()) || levels.isComplex()) {
        throw Error("detcoef: levels must be real numeric integers",
                    0, 0, "detcoef", "", "numkit:detcoef:level");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto lv = coerce::viewDouble(levels, scratch);
    if (outs.size() >= 2u) {
        fillOutputs(outs, lv.size(), [&](keel::usize idx) {
            const keel::i32 lev = argcheck::expectedPositiveInteger(lv[idx], 3, "level", "detcoef");
            return detcoefSingle(c, l, lev, isCol, mr);
        });
    } else if (!outs.empty()) {
        outs[0] = cells::fromGrid(1u, lv.size(), mr, [&](keel::usize, keel::usize col) {
            const keel::i32 lev = argcheck::expectedPositiveInteger(lv[col], 3, "level", "detcoef");
            return detcoefSingle(c, l, lev, isCol, mr);
        });
    }
}

void wenergy(const Value &c,
             const Value &l,
             keel::MutArrayRef<Value> outs,
             keel::Allocator *mr)
{
    if (l.numel() < 3u) {
        throw Error("wenergy: L must have at least 3 entries", 0, 0, "wenergy", "", "numkit:wenergy:size");
    }
    const auto lv = internal::readBookkeeping1D(l, "wenergy", "numkit:wenergy:size", mr);
    const keel::usize nLev = lv.size() - 2u;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> ed(nLev, 0.0, mr);
    const auto eaRes = stem::wavelet::wenergy(coerce::viewDouble(c, scratch), lv.as_ref(), ed.as_mut_ref());
    const keel::f64 ea = eaRes.is_ok() ? *eaRes : 0.0;
    fillOutputs(outs, 2u, [&](keel::usize idx) {
        return (idx == 0u) ? Value::scalar(ea, mr)
                           : internal::rowFromReal(ed.as_ref(), ValueType::DOUBLE, mr);
    });
}

Value upcoef(const Value &type,
             const Value &x,
             const Value &wnameOrLo,
             const Value &arg4,
             const Value &arg5,
             const Value &arg6,
             keel::Allocator *mr)
{
    const keel::String o = internal::lowerCopy(internal::argString(type, "upcoef: type must be 'a' or 'd'"));
    if (o != "a" && o != "d") {
        throw Error("upcoef: type must be 'a' or 'd'", 0, 0, "upcoef", "", "numkit:upcoef:type");
    }
    const bool hasName = wnameOrLo.isText();
    if (hasName && !arg6.isUnset()) argcheck::checkNargin(6u, 3u, 5u, "upcoef");
    if (!hasName && (arg4.isUnset() || arg4.isText())) {
        throw Error("upcoef: custom-filter form requires (O, X, Lo_R, Hi_R)",
                    0, 0, "upcoef", "", "numkit:upcoef:nargin");
    }
    const Value &nVal = hasName ? arg4 : arg5;
    const Value &lenVal = hasName ? arg5 : arg6;
    const keel::i32 nPos = hasName ? 4 : 5;
    const keel::i32 n = nVal.isUnset()
        ? 1
        : argcheck::expectedInteger(argcheck::expectedReal(nVal, nPos, "n", "upcoef"), nPos, "n", "upcoef");
    if (!nVal.isUnset()) {
        argcheck::expectedNonNegative(keel::f64(n), nPos, "n", "upcoef");
    }
    keel::i64 len = -1;
    if (!lenVal.isUnset() && !lenVal.isEmpty()) {
        const keel::i32 lPos = nPos + 1;
        const keel::f64 ld = argcheck::expectedReal(lenVal, lPos, "L", "upcoef");
        if (!keel::is_finite(ld) || !keel::is_integer(ld) || ld < 0.0 || ld > 9007199254740992.0) {
            throw Error("upcoef: L must be a finite non-negative integer",
                        0, 0, "upcoef", "", "numkit:upcoef:LOutOfRange");
        }
        len = keel::as<keel::i64>(ld);
    }
    const bool isCol = internal::isColVec(x);
    if (x.numel() == 0u) return Value::matrix(isCol ? 0u : 1u, isCol ? 1u : 0u, ValueType::DOUBLE, mr);

    keel::Array<keel::f64> loStorage(mr);
    keel::Array<keel::f64> hiStorage(mr);
    if (hasName) {
        auto fb = internal::lookupFilterBank(wnameOrLo.toString(), mr);
        loStorage = keel::move(fb.lo_r);
        hiStorage = keel::move(fb.hi_r);
    } else {
        loStorage = internal::readRealFilterVec(wnameOrLo, "upcoef", "numkit:upcoef:filt",
                                                "upcoef: Lo_R and Hi_R must be real numeric");
        hiStorage = internal::readRealFilterVec(arg4, "upcoef", "numkit:upcoef:filt",
                                                "upcoef: Lo_R and Hi_R must be real numeric");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto yRes = stem::wavelet::upcoef(coerce::viewDouble(x, scratch), loStorage.as_ref(), hiStorage.as_ref(),
                                      o == "d", n, len, mr);
    if (!yRes.is_ok()) {
        throw Error("upcoef: failed to upsample coefficients", 0, 0, "upcoef", "", "numkit:upcoef:failed");
    }
    return internal::vecFromReal(yRes->as_ref(), isCol, ValueType::DOUBLE, mr);
}

Value wrcoef(const Value &type,
             const Value &c,
             const Value &l,
             const Value &wnameOrLo,
             const Value &hiOrN,
             const Value &nOpt,
             keel::Allocator *mr)
{
    if (!type.isText()) {
        throw Error("wrcoef: type must be a character vector ('a' or 'd')",
                    0, 0, "wrcoef", "", "numkit:wrcoef:type");
    }
    const keel::String tl = internal::lowerCopy(type.toString());
    if (tl != "a" && tl != "d") {
        throw Error("wrcoef: type must be 'a' or 'd'", 0, 0, "wrcoef", "", "numkit:wrcoef:type");
    }

    const bool hasName = wnameOrLo.isText();
    if (hasName && !nOpt.isUnset()) {
        argcheck::checkNargin(6u, 4u, 5u, "wrcoef");
    }
    if (!hasName && hiOrN.isUnset()) {
        argcheck::checkNargin(4u, 5u, 6u, "wrcoef");
    }

    const keel::i32 n = hasName ? parseWrcoefLevel(hiOrN) : parseWrcoefLevel(nOpt);
    if (n < -1) {
        throw Error("wrcoef: level n must be a non-negative integer",
                    0, 0, "wrcoef", "", "numkit:wrcoef:level");
    }
    if (l.numel() < 3u) {
        throw Error("wrcoef: l must have at least 3 entries", 0, 0, "wrcoef", "", "numkit:wrcoef:l");
    }
    const keel::i32 nMax = keel::as<keel::i32>(l.numel()) - 2;
    const keel::i32 effN = (n == -1) ? nMax : n;
    if ((tl == "a" && (effN < 0 || effN > nMax)) ||
        (tl == "d" && (effN < 1 || effN > nMax))) {
        throw Error(keel::format("wrcoef: level out of range for type '{}'", tl),
                    0, 0, "wrcoef", "", "numkit:wrcoef:level");
    }

    const auto lv = internal::readBookkeeping1D(l, "wrcoef", "numkit:wrcoef:cl", mr);
    if (c.numel() != stem::wavelet::bookkeeping_1d_needed(lv.as_ref())) {
        throw Error("wrcoef: c length does not match l bookkeeping", 0, 0, "wrcoef", "", "numkit:wrcoef:cl");
    }

    keel::Array<keel::f64> loStorage(mr);
    keel::Array<keel::f64> hiStorage(mr);
    keel::ArrayRef<keel::f64> loR;
    keel::ArrayRef<keel::f64> hiR;
    if (hasName) {
        auto fb = internal::lookupFilterBank(wnameOrLo.toString(), mr);
        loStorage = keel::move(fb.lo_r);
        hiStorage = keel::move(fb.hi_r);
        loR = loStorage.as_ref();
        hiR = hiStorage.as_ref();
    } else {
        loStorage = internal::readRealFilterVec(
            wnameOrLo, "wrcoef", "numkit:wrcoef:filt", "wrcoef: Lo_R and Hi_R must be real numeric filter vectors");
        hiStorage = internal::readRealFilterVec(
            hiOrN, "wrcoef", "numkit:wrcoef:filt", "wrcoef: Lo_R and Hi_R must be real numeric filter vectors");
        loR = loStorage.as_ref();
        hiR = hiStorage.as_ref();
        if (loR.size() < 2u || hiR.size() != loR.size()) {
            throw Error("wrcoef: filter length < 2 or Lo_R/Hi_R length mismatch",
                        0, 0, "wrcoef", "", "numkit:wrcoef:filt");
        }
    }

    const bool isCol = internal::isColVec(c);
    const bool isDetail = (tl == "d");
    const keel::i32 kLevel = (isDetail && n >= 1) ? (n - 1) : n;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto recRes = stem::wavelet::wrcoef(coerce::viewDouble(c, scratch), lv.as_ref(), loR, hiR, isDetail, kLevel, mr);
    if (!recRes.is_ok()) {
        throw Error("wrcoef: failed to reconstruct branch", 0, 0, "wrcoef", "", "numkit:wrcoef:cl");
    }
    return internal::vecFromReal(recRes->as_ref(), isCol, ValueType::DOUBLE, mr);
}

} // namespace numkit::wavelet
