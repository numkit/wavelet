// Stationary (a trous) and maximal-overlap discrete wavelet transforms.

#include "wavelet_internal.hpp"

#include <keel/vmath.h>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::wavelet {

namespace {

stem::wavelet::IswtQuantize mapIswtQuantize(ValueType vt) noexcept
{
    struct MapEntry {
        ValueType vt;
        stem::wavelet::IswtQuantize q;
    };
    static constexpr MapEntry kTable[] = {
        {ValueType::DOUBLE, stem::wavelet::IswtQuantize::F64},
        {ValueType::SINGLE, stem::wavelet::IswtQuantize::F32},
        {ValueType::INT8,   stem::wavelet::IswtQuantize::I8},
        {ValueType::INT16,  stem::wavelet::IswtQuantize::I16},
        {ValueType::INT32,  stem::wavelet::IswtQuantize::I32},
        {ValueType::INT64,  stem::wavelet::IswtQuantize::I64},
        {ValueType::UINT8,  stem::wavelet::IswtQuantize::U8},
        {ValueType::UINT16, stem::wavelet::IswtQuantize::U16},
        {ValueType::UINT32, stem::wavelet::IswtQuantize::U32},
        {ValueType::UINT64, stem::wavelet::IswtQuantize::U64},
    };
    const keel::usize idx = keel::find_if(keel::ArrayRef<MapEntry>(kTable),
                                          [vt](const MapEntry &e) { return e.vt == vt; });
    return (idx != keel::kInvalidIndex) ? kTable[idx].q : stem::wavelet::IswtQuantize::F64;
}

keel::Array<keel::f64> extractSwtFilterVec(const Value &v, keel::StringRef fn)
{
    if (!v.isNumeric() || v.isEmpty() || v.isComplex() || !v.dims().isVector()) {
        throw Error(keel::format("{}: expected real numeric filter vector", fn),
                    0, 0, fn, "", keel::format("numkit:{}:filter", fn));
    }
    return coerce::toDoubleArray(v);
}

void checkSwtArgs(const Value &x, keel::i32 n,
                  keel::ArrayRef<keel::f64> loD,
                  keel::ArrayRef<keel::f64> hiD)
{
    if (n < 1) {
        throw Error("swt: level must be >= 1", 0, 0, "swt", "", "numkit:swt:level");
    }
    if (loD.size() < 2u || (loD.size() % 2u) != 0u || loD.size() != hiD.size()) {
        throw Error("swt: filter vectors must have matching even length >= 2",
                    0, 0, "swt", "", "numkit:swt:filter");
    }
    const keel::usize lenX = x.numel();
    if (lenX > 0u) {
        const keel::usize needed = keel::as<keel::usize>(1) << n;
        if ((lenX % needed) != 0u) {
            throw Error("swt: signal length must be divisible by 2^n",
                        0, 0, "swt", "", "numkit:swt:size");
        }
    }
}

void throwIswtError(const keel::Error &err, keel::usize nCols, keel::usize hRows)
{
    if (err.code == keel::ErrorCode::InvalidData) {
        throw Error(keel::format("iswt: too few columns ({}) for {} levels.", nCols, hRows),
                    0, 0, "iswt", "", "numkit:iswt:expectedVector");
    }
    if (err.code == keel::ErrorCode::OutOfRange) {
        throw Error("iswt: wavelet filter too long for coefficient sequence length.",
                    0, 0, "iswt", "", "numkit:iswt:badsubscript");
    }
    throw Error("iswt: failed to reconstruct signal", 0, 0, "iswt", "", "numkit:iswt:size");
}

} // namespace

void swt(const Value &x,
         const Value &nVal,
         const Value &wnameOrLo,
         const Value &hiDVal,
         keel::MutArrayRef<Value> outs,
         keel::Allocator *mr)
{
    const keel::i32 lev = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nVal, 2, "level", "swt"), 2, "level", "swt");

    keel::Array<keel::f64> loStorage(mr);
    keel::Array<keel::f64> hiStorage(mr);
    if (hiDVal.isUnset()) {
        auto fb = internal::lookupFilterBank(internal::argString(wnameOrLo), mr);
        loStorage = keel::move(fb.lo_d);
        hiStorage = keel::move(fb.hi_d);
    } else {
        loStorage = extractSwtFilterVec(wnameOrLo, "swt");
        hiStorage = extractSwtFilterVec(hiDVal, "swt");
    }
    checkSwtArgs(x, lev, loStorage.as_ref(), hiStorage.as_ref());

    const keel::usize lenX = x.numel();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (outs.size() >= 2u) {
        if (lenX == 0u) {
            fillOutputs(outs, 2u, [&](keel::usize) {
                return Value::matrix(keel::as<keel::usize>(lev), 0u, ValueType::DOUBLE, mr);
            });
            return;
        }
        auto res = stem::wavelet::swt_ad(coerce::viewDouble(x, scratch), lev, loStorage.as_ref(),
                                         hiStorage.as_ref(), mr);
        if (!res.is_ok()) throw Error("swt: signal length must be divisible by 2^n", 0, 0, "swt", "", "numkit:swt:size");
        fillOutputs(outs, 2u, [&](keel::usize idx) {
            return internal::matFromReal(idx == 0u ? res->swa.as_ref() : res->swd.as_ref(),
                                         res->levels, res->length, ValueType::DOUBLE, mr);
        });
        return;
    }

    if (lenX == 0u) {
        if (!outs.empty()) {
            outs[0] = Value::matrix(keel::as<keel::usize>(lev + 1), 0u, ValueType::DOUBLE, mr);
        }
        return;
    }
    auto res = stem::wavelet::swt_packed(coerce::viewDouble(x, scratch), lev, loStorage.as_ref(),
                                         hiStorage.as_ref(), mr);
    if (!res.is_ok()) throw Error("swt: signal length must be divisible by 2^n", 0, 0, "swt", "", "numkit:swt:size");
    if (!outs.empty()) {
        outs[0] = internal::matFromReal(res->w.as_ref(), res->levels + 1u, res->length, ValueType::DOUBLE, mr);
    }
}

Value iswt(const Value &in1,
           const Value &in2,
           const Value &in3,
           const Value &in4,
           keel::Allocator *mr)
{
    const bool a2Text = in2.isText();
    const bool a3Text = !in3.isUnset() && (in3.isText());

    keel::Array<keel::f64> loStorage(mr);
    keel::Array<keel::f64> hiStorage(mr);
    bool swcForm = false;

    if (!a2Text && in3.isUnset() && in4.isUnset()) {
        throw Error("iswt: expected (swc, wname) or (swa, swd, wname)", 0, 0, "iswt", "", "numkit:iswt:nargin");
    }
    if (a2Text && in3.isUnset() && in4.isUnset()) {
        swcForm = true;
        auto fb = internal::lookupFilterBank(in2.toString(), mr);
        loStorage = keel::move(fb.lo_r);
        hiStorage = keel::move(fb.hi_r);
    } else if (!a2Text && a3Text && in4.isUnset()) {
        swcForm = false;
        auto fb = internal::lookupFilterBank(in3.toString(), mr);
        loStorage = keel::move(fb.lo_r);
        hiStorage = keel::move(fb.hi_r);
    } else if (!a2Text && !a3Text && in4.isUnset()) {
        swcForm = true;
        loStorage = extractSwtFilterVec(in2, "iswt");
        hiStorage = extractSwtFilterVec(in3, "iswt");
    } else if (!a2Text && !a3Text && !in4.isUnset()) {
        swcForm = false;
        loStorage = extractSwtFilterVec(in3, "iswt");
        hiStorage = extractSwtFilterVec(in4, "iswt");
    } else {
        throw Error("iswt: expected (swc, wname) or (swa, swd, wname)", 0, 0, "iswt", "", "numkit:iswt:nargin");
    }

    if (loStorage.size() < 2u || (loStorage.size() % 2u) != 0u || loStorage.size() != hiStorage.size()) {
        throw Error("iswt: filter vectors must have matching even length >= 2",
                    0, 0, "iswt", "", "numkit:iswt:filter");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (swcForm) {
        internal::requireNonempty(in1, "iswt", "SWC", 1);
        internal::requireWaveClass(in1, "iswt", "SWC", 1, internal::WvClasses::IntWavelet);
        if (in1.dims().rows() < 2u) return in1;
        auto res = stem::wavelet::iswt_swc(coerce::viewMatDouble(in1, scratch), loStorage.as_ref(),
                                           hiStorage.as_ref(), mapIswtQuantize(in1.type()), scratch.allocator());
        if (!res.is_ok()) throwIswtError(res.error(), in1.dims().cols(), in1.dims().rows());
        return internal::rowFromReal(res->as_ref(), in1.type(), mr);
    }

    internal::requireNonempty(in1, "iswt", "SWA", 1);
    internal::requireWaveClass(in1, "iswt", "SWA", 1, internal::WvClasses::IntWavelet);
    internal::requireNonempty(in2, "iswt", "SWD", 2);
    internal::requireWaveClass(in2, "iswt", "SWD", 2, internal::WvClasses::IntWavelet);
    if (in1.dims().cols() != in2.dims().cols()) {
        throw Error(keel::format("iswt: the number of columns of SWA ({}) and SWD ({}) must be the same.",
                                 in1.dims().cols(), in2.dims().cols()),
                    0, 0, "iswt", "", "numkit:iswt:InvSWTCSize");
    }
    auto res = stem::wavelet::iswt_ad(coerce::viewMatDouble(in1, scratch), coerce::viewMatDouble(in2, scratch),
                                      loStorage.as_ref(), hiStorage.as_ref(),
                                      mapIswtQuantize(in1.type()), scratch.allocator());
    if (!res.is_ok()) throwIswtError(res.error(), in2.dims().cols(), in2.dims().rows());
    return internal::rowFromReal(res->as_ref(), in1.type(), mr);
}

Value modwt(const Value &x,
            const Value &opt1,
            const Value &opt2,
            const Value &opt3,
            keel::Allocator *mr)
{
    const keel::usize lenX = x.numel();
    const keel::i32 maxLev = (lenX >= 2u)
        ? keel::as<keel::i32>(keel::floor(keel::log2(keel::as<keel::f64>(lenX))))
        : 1;
    keel::i32 lev = maxLev;
    keel::String wname("sym4");
    bool reflection = false;

    auto isBoundaryStr = [](const Value &v, bool &isRef) {
        if (!v.isText()) return false;
        const keel::String b = internal::lowerCopy(v.toString());
        if (b == "reflection") { isRef = true; return true; }
        if (b == "periodic")   { isRef = false; return true; }
        return false;
    };

    if (!opt1.isUnset()) {
        if (isBoundaryStr(opt1, reflection) && opt2.isUnset() && opt3.isUnset()) {
            // (x, boundary)
        } else if (opt1.isText()) {
            wname = opt1.toString();
            if (!opt2.isUnset()) {
                if (isBoundaryStr(opt2, reflection)) {
                    // (x, wname, boundary)
                } else {
                    lev = argcheck::expectedPositiveInteger(
                        argcheck::expectedReal(opt2, 3, "level", "modwt"), 3, "level", "modwt");
                }
            }
        } else {
            lev = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(opt1, 2, "level", "modwt"), 2, "level", "modwt");
            if (!opt2.isUnset() && opt2.isText()) {
                if (!isBoundaryStr(opt2, reflection)) {
                    wname = opt2.toString();
                }
            }
        }
    }
    if (!opt3.isUnset()) {
        if (!isBoundaryStr(opt3, reflection)) {
            throw Error("modwt: boundary must be 'periodic' or 'reflection'",
                        0, 0, "modwt", "", "numkit:modwt:boundary");
        }
    }
    if (lev < 1 || (lenX >= 2u && lev > maxLev)) {
        throw Error("modwt: level out of range [1, floor(log2(N))]", 0, 0, "modwt", "", "numkit:modwt:level");
    }
    if (lenX == 0u) return Value::matrix(keel::as<keel::usize>(lev + 1), 0u, ValueType::DOUBLE, mr);

    const auto fb = internal::lookupFilterBank(wname, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> extBuf(scratch.allocator());
    keel::ArrayRef<keel::f64> sig = coerce::viewDouble(x, scratch);
    if (reflection) {
        auto extRes = stem::wavelet::wextend_1d(
            sig, keel::as<keel::i64>(lenX), stem::wavelet::ExtendSide::Right,
            stem::wavelet::ExtendMode::Sym, scratch.allocator());
        if (!extRes.is_ok()) throw Error("modwt: extension failed", 0, 0, "modwt", "", "numkit:modwt:failed");
        extBuf = keel::move(*extRes);
        sig = extBuf.as_ref();
    }
    auto wRes = stem::wavelet::modwt(sig, lev, fb, mr);
    if (!wRes.is_ok()) throw Error("modwt: failed to compute MODWT", 0, 0, "modwt", "", "numkit:modwt:failed");
    return internal::matFromReal(wRes->w.as_ref(), wRes->levels + 1u, wRes->length, ValueType::DOUBLE, mr);
}

Value imodwt(const Value &w, const Value &wnameVal, const Value &boundaryVal, keel::Allocator *mr)
{
    internal::requireWaveClass(w, "imodwt", "W", 1, internal::WvClasses::FloatOnly, true);
    const keel::usize h = w.dims().rows();
    const keel::usize n = w.dims().cols();
    if (h < 2u || n < 2u) {
        throw Error(keel::format("imodwt: W must be at least 2-by-2 (got a {} array).", w.dims().toString()),
                    0, 0, "imodwt", "", "numkit:imodwt:size");
    }
    keel::String wname("sym4");
    bool reflection = false;
    auto parseBnd = [&](const Value &bv) {
        const keel::String b = internal::lowerCopy(internal::argString(bv));
        if (b == "reflection") reflection = true;
        else if (b == "periodic") reflection = false;
        else {
            throw Error("imodwt: boundary must be 'periodic' or 'reflection'",
                        0, 0, "imodwt", "", "numkit:imodwt:boundary");
        }
    };
    if (!wnameVal.isUnset()) {
        const keel::String wStr = internal::argString(wnameVal);
        const keel::String low = internal::lowerCopy(wStr);
        if (boundaryVal.isUnset() && (low == "periodic" || low == "reflection")) {
            reflection = (low == "reflection");
        } else {
            wname = keel::String(wStr.as_ref());
        }
    }
    if (!boundaryVal.isUnset()) {
        parseBnd(boundaryVal);
    }
    if (reflection && (n % 2u) != 0u) {
        throw Error("imodwt: 'reflection' boundary requires an even number of columns in W",
                    0, 0, "imodwt", "", "numkit:imodwt:size");
    }

    const auto fb = internal::lookupFilterBank(wname, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::usize outLen = reflection ? (n / 2u) : n;

    if (!w.isComplex()) {
        auto aRes = stem::wavelet::imodwt(coerce::viewMatDouble(w, scratch), fb, scratch.allocator());
        if (!aRes.is_ok()) throw Error("imodwt: failed to reconstruct MODWT", 0, 0, "imodwt", "", "numkit:imodwt:size");
        return internal::rowFromReal(keel::ArrayRef<keel::f64>(aRes->data(), outLen), w.type(), mr);
    }

    const keel::usize total = h * n;
    keel::Array<keel::f64> wR(total, scratch.allocator());
    keel::Array<keel::f64> wI(total, scratch.allocator());
    const auto wv = coerce::viewComplex(w, scratch);
    keel::vmath::real(wv.data(), wR.data(), total);
    keel::vmath::imag(wv.data(), wI.data(), total);
    auto rRes = stem::wavelet::imodwt(keel::MatRef<keel::f64>(wR.as_ref(), h, n), fb, scratch.allocator());
    auto iRes = stem::wavelet::imodwt(keel::MatRef<keel::f64>(wI.as_ref(), h, n), fb, scratch.allocator());
    if (!rRes.is_ok() || !iRes.is_ok()) {
        throw Error("imodwt: failed to reconstruct MODWT", 0, 0, "imodwt", "", "numkit:imodwt:size");
    }
    Value y = createComplexMatrix(1u, outLen, mr);
    keel::vmath::pack_complex(rRes->data(), iRes->data(), y.dataMut<keel::c64>(), outLen);
    return numkit::coerce::narrowDoubleToSingleIf(y, w.type() == ValueType::COMPLEX_SINGLE, mr);
}

} // namespace numkit::wavelet
