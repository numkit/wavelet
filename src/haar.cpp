// Haar lifting (haart/ihaart), dyadic resampling (dyaddown/dyadup), and wmaxlev.

#include "wavelet_internal.hpp"
#include <keel/core.h>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::wavelet {

namespace {

void applyIhaartOpt(const Value &arg, keel::i32 &level, bool &integerMode)
{
    if (arg.isUnset()) return;
    if (arg.isText()) {
        const keel::String flag = internal::lowerCopy(arg.toString());
        if (flag == "integer")         integerMode = true;
        else if (flag == "noninteger") integerMode = false;
        else {
            throw Error(keel::format("ihaart: integerflag must be 'noninteger' or 'integer' (got '{}')", flag),
                        0, 0, "ihaart", "", "numkit:ihaart:flag");
        }
        return;
    }
    const keel::f64 lvld = arg.toScalar();
    if (!(lvld >= 0.0)) {
        throw Error("ihaart: expected input number 3, LEVEL, to be a scalar with value >= 0",
                    0, 0, "ihaart", "", "numkit:ihaart:level");
    }
    if (lvld != keel::floor(lvld)) {
        throw Error("ihaart: expected LEVEL to be an integer", 0, 0, "ihaart", "", "numkit:ihaart:level");
    }
    level = keel::as<keel::i32>(lvld);
}

void applyDyadOpt(const Value &arg, keel::i32 argPos, keel::i32 &odd, char &type)
{
    if (arg.isUnset()) return;
    if (arg.isText()) {
        const keel::String s = arg.toString();
        if (!s.empty()) type = s.data()[0];
        return;
    }
    odd = (argcheck::expectedInteger(
               argcheck::expectedReal(arg, argPos, "odd", "dyadup"),
               argPos, "odd", "dyadup") != 0)
              ? 1
              : 0;
}

char checkDyadType(char raw)
{
    const char c = keel::to_ascii_lower(raw);
    if (c != 'c' && c != 'r' && c != 'm') {
        throw Error("dyad: type must be 'c', 'r', or 'm'", 0, 0, "dyad", "", "numkit:dyad:type");
    }
    return c;
}

stem::wavelet::DyadAxis mapDyadAxis(char type) noexcept
{
    if (type == 'c') return stem::wavelet::DyadAxis::Cols;
    if (type == 'r') return stem::wavelet::DyadAxis::Rows;
    return stem::wavelet::DyadAxis::Both;
}

} // namespace

void haart(const Value &x,
           const Value &levelVal,
           const Value &flagVal,
           keel::MutArrayRef<Value> outs,
           keel::Allocator *mr)
{
    keel::i32 level = 0;
    bool integerMode = false;
    auto parseIntFlag = [&](const Value &fv) {
        if (!fv.isText()) {
            throw Error("haart: integerflag must be 'noninteger' or 'integer'",
                        0, 0, "haart", "", "numkit:haart:flag");
        }
        const keel::String flag = internal::lowerCopy(fv.toString());
        if (flag == "integer")         integerMode = true;
        else if (flag == "noninteger") integerMode = false;
        else {
            throw Error(keel::format("haart: integerflag must be 'noninteger' or 'integer' (got '{}')", flag),
                        0, 0, "haart", "", "numkit:haart:flag");
        }
    };
    if (!levelVal.isUnset() && !levelVal.isEmpty()) {
        if (levelVal.isText()) {
            parseIntFlag(levelVal);
            if (!flagVal.isUnset()) {
                throw Error("haart: too many flags specified", 0, 0, "haart", "", "numkit:haart:nargin");
            }
        } else {
            const keel::f64 lvld = levelVal.toScalar();
            if (!(lvld > 0.0)) {
                throw Error("haart: expected LEVEL to be positive", 0, 0, "haart", "", "numkit:haart:level");
            }
            if (lvld != keel::floor(lvld)) {
                throw Error("haart: expected LEVEL to be an integer", 0, 0, "haart", "", "numkit:haart:level");
            }
            level = keel::as<keel::i32>(lvld);
        }
    }
    if (!flagVal.isUnset()) {
        parseIntFlag(flagVal);
    }

    if (x.numel() == 0u) {
        throw Error("haart: expected input number 1, X, to be nonempty",
                    0, 0, "haart", "", "numkit:haart:empty");
    }
    const keel::usize rows = x.dims().rows();
    const keel::usize cols = x.dims().cols();
    const bool isVec = (rows <= 1u) || (cols <= 1u);
    const keel::usize colLen = isVec ? (rows * cols) : rows;
    const keel::usize ncols = isVec ? 1u : cols;
    if (colLen < 2u || (colLen % 2u) != 0u) {
        throw Error("haart: the data length must be even.", 0, 0, "haart", "", "numkit:haart:even");
    }
    const keel::i32 maxLev = stem::wavelet::haar_max_level(colLen);
    const keel::i32 lev = (level == 0) ? maxLev : level;
    if (lev > maxLev) {
        throw Error(keel::format("haart: expected LEVEL to be a scalar with value <= {}", maxLev),
                    0, 0, "haart", "", "numkit:haart:level");
    }
    if (integerMode && x.isComplex()) {
        throw Error("haart: integer mode is not supported for complex data",
                    0, 0, "haart", "", "numkit:haart:flag");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.isComplex()) {
        auto hp = stem::wavelet::haart_pyramid(
            keel::MatRef<keel::c64>(coerce::viewComplex(x, scratch), colLen, ncols), lev, mr);
        if (!hp.is_ok()) throw Error("haart: pyramid failed", 0, 0, "haart", "", "numkit:haart:failed");
        fillOutputs(outs, 2u, [&](keel::usize idx) {
            if (idx == 0u) {
                return fromBuffer(Dims(hp->a_rows, hp->cols), hp->a.as_ref(), ValueType::COMPLEX, mr);
            }
            if (lev == 1) {
                return fromBuffer(Dims(hp->detail_rows[0], hp->cols),
                                         hp->details[0].as_ref(), ValueType::COMPLEX, mr);
            }
            return cells::fromGrid(1u, keel::as<keel::usize>(lev), mr,
                                       [&](keel::usize, keel::usize c) {
                return fromBuffer(Dims(hp->detail_rows[c], hp->cols),
                                         hp->details[c].as_ref(), ValueType::COMPLEX, mr);
            });
        });
        return;
    }

    auto hp = stem::wavelet::haart_pyramid(
        keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), colLen, ncols), lev, integerMode, mr);
    if (!hp.is_ok()) throw Error("haart: pyramid failed", 0, 0, "haart", "", "numkit:haart:failed");
    fillOutputs(outs, 2u, [&](keel::usize idx) {
        if (idx == 0u) {
            return internal::matFromReal(hp->a.as_ref(), hp->a_rows, hp->cols, ValueType::DOUBLE, mr);
        }
        if (lev == 1) {
            return internal::matFromReal(hp->details[0].as_ref(),
                                         hp->detail_rows[0], hp->cols, ValueType::DOUBLE, mr);
        }
        return cells::fromGrid(1u, keel::as<keel::usize>(lev), mr,
                                   [&](keel::usize, keel::usize c) {
            return internal::matFromReal(hp->details[c].as_ref(),
                                         hp->detail_rows[c], hp->cols, ValueType::DOUBLE, mr);
        });
    });
}

Value ihaart(const Value &a,
             const Value &d,
             const Value &opt1,
             const Value &opt2,
             keel::Allocator *mr)
{
    if (a.numel() == 0u) {
        throw Error("ihaart: expected input number 1, A, to be nonempty",
                    0, 0, "ihaart", "", "numkit:ihaart:emptyA");
    }
    internal::requireWaveClass(a, "ihaart", "A", 1, internal::WvClasses::FloatOnly, true);

    keel::i32 level = 0;
    bool integerMode = false;
    applyIhaartOpt(opt1, level, integerMode);
    applyIhaartOpt(opt2, level, integerMode);

    const bool isCell = d.isCell();
    const keel::usize nLevels = isCell ? d.numel() : 1u;
    if (nLevels == 0u || (!isCell && d.numel() == 0u)) {
        throw Error("ihaart: detail array is empty", 0, 0, "ihaart", "", "numkit:ihaart:emptyD");
    }
    if (level >= keel::as<keel::i32>(nLevels)) {
        throw Error(keel::format("ihaart: expected input number 3, LEVEL, to be a scalar with value < {}", nLevels),
                    0, 0, "ihaart", "", "numkit:ihaart:level");
    }
    if (integerMode && a.isComplex()) {
        throw Error("ihaart: integer mode is not supported for complex data",
                    0, 0, "ihaart", "", "numkit:ihaart:flag");
    }

    const keel::usize aRows = a.dims().rows();
    const keel::usize aCols = a.dims().cols();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::MatRef<keel::f64>> detRefs(nLevels, scratch.allocator());

    auto validateDetail = [&](keel::usize idx, const Value &elem) {
        internal::requireWaveClass(elem, "ihaart", "D", 2, internal::WvClasses::FloatOnly, false);
        if (elem.numel() == 0u) {
            throw Error("ihaart: detail level is empty", 0, 0, "ihaart", "", "numkit:ihaart:detail");
        }
        const keel::usize expRows = aRows << (nLevels - 1u - idx);
        if (elem.dims().rows() != expRows || elem.dims().cols() != aCols) {
            throw Error("ihaart: detail dimensions are inconsistent with the approximation",
                        0, 0, "ihaart", "", "numkit:ihaart:dimMismatch");
        }
        detRefs[idx] = coerce::viewMatDouble(elem, scratch);
    };

    if (isCell) cells::forEach(d, validateDetail);
    else        validateDetail(0u, d);

    if (a.isComplex()) {
        auto res = stem::wavelet::ihaart_pyramid(
            coerce::viewMatComplex(a, scratch), detRefs.as_ref(), level, mr);
        if (!res.is_ok()) throw Error("ihaart: reconstruction failed", 0, 0, "ihaart", "", "numkit:ihaart:dimMismatch");
        return fromBuffer(Dims(res->rows, res->cols), res->data.as_ref(), ValueType::COMPLEX, mr);
    }

    auto res = stem::wavelet::ihaart_pyramid(
        coerce::viewMatDouble(a, scratch), detRefs.as_ref(), level, integerMode, mr);
    if (!res.is_ok()) throw Error("ihaart: reconstruction failed", 0, 0, "ihaart", "", "numkit:ihaart:dimMismatch");
    const ValueType outType = (a.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;
    return internal::matFromReal(res->data.as_ref(), res->rows, res->cols, outType, mr);
}

Value dyaddown(const Value &x, const Value &opt1, const Value &opt2, keel::Allocator *mr)
{
    keel::i32 odd = 0;
    char type = 'c';
    applyDyadOpt(opt1, 2, odd, type);
    applyDyadOpt(opt2, 3, odd, type);
    type = checkDyadType(type);

    keel::usize rows = 0u;
    keel::usize cols = 0u;
    internal::readVecShape(x, rows, cols);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);

    if (rows <= 1u || cols <= 1u) {
        const keel::usize n = rows * cols;
        const keel::usize outN = (odd == 0) ? (n / 2u) : ((n + 1u) / 2u);
        keel::usize outR = 0u;
        keel::usize outC = 0u;
        internal::outVecShape(cols == 1u && rows > 1u, outN, outR, outC);
        Value y = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
        if (outN == 0u) return y;
        keel::discard(stem::wavelet::dyaddown_1d(xv, odd != 0, keel::MutArrayRef<keel::f64>(y.dataMut<keel::f64>(), outN)));
        return y;
    }

    const keel::usize outRSub = (odd == 0) ? (rows / 2u) : ((rows + 1u) / 2u);
    const keel::usize outCSub = (odd == 0) ? (cols / 2u) : ((cols + 1u) / 2u);
    const keel::usize resR = (type == 'c') ? rows : outRSub;
    const keel::usize resC = (type == 'r') ? cols : outCSub;
    Value y = Value::matrix(resR, resC, ValueType::DOUBLE, mr);
    if (resR == 0u || resC == 0u) return y;
    keel::discard(stem::wavelet::dyaddown_2d(
        keel::MatRef<keel::f64>(xv, rows, cols), odd != 0, mapDyadAxis(type),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(y.dataMut<keel::f64>(), resR * resC), resR, resC)));
    return y;
}

Value dyadup(const Value &x, const Value &opt1, const Value &opt2, keel::Allocator *mr)
{
    keel::i32 odd = 1;
    char type = 'c';
    applyDyadOpt(opt1, 2, odd, type);
    applyDyadOpt(opt2, 3, odd, type);
    type = checkDyadType(type);

    keel::usize rows = 0u;
    keel::usize cols = 0u;
    internal::readVecShape(x, rows, cols);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, scratch);

    if (rows <= 1u || cols <= 1u) {
        const keel::usize n = rows * cols;
        const keel::usize outN = (n == 0u) ? 0u : ((odd == 0) ? (2u * n - 1u) : (2u * n + 1u));
        keel::usize outR = 0u;
        keel::usize outC = 0u;
        internal::outVecShape(cols == 1u && rows > 1u, outN, outR, outC);
        Value y = Value::matrix(outR, outC, ValueType::DOUBLE, mr);
        if (outN == 0u) return y;
        keel::discard(stem::wavelet::dyadup_1d(xv, odd != 0, keel::MutArrayRef<keel::f64>(y.dataMut<keel::f64>(), outN)));
        return y;
    }

    const keel::usize outRUp = (rows == 0u) ? 0u : ((odd == 0) ? (2u * rows - 1u) : (2u * rows + 1u));
    const keel::usize outCUp = (cols == 0u) ? 0u : ((odd == 0) ? (2u * cols - 1u) : (2u * cols + 1u));
    const keel::usize resR = (type == 'c') ? rows : outRUp;
    const keel::usize resC = (type == 'r') ? cols : outCUp;
    Value y = Value::matrix(resR, resC, ValueType::DOUBLE, mr);
    if (resR == 0u || resC == 0u) return y;
    keel::discard(stem::wavelet::dyadup_2d(
        keel::MatRef<keel::f64>(xv, rows, cols), odd != 0, mapDyadAxis(type),
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(y.dataMut<keel::f64>(), resR * resC), resR, resC)));
    return y;
}

Value wmaxlev(const Value &sz, const Value &wname, keel::Allocator *mr)
{
    if (!wname.isText()) {
        throw Error("wmaxlev: wname must be a character vector", 0, 0, "wmaxlev", "", "numkit:wmaxlev:type");
    }
    if (sz.numel() == 0u) {
        throw Error("wmaxlev: N must not be empty", 0, 0, "wmaxlev", "", "numkit:wmaxlev:empty");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto nv = coerce::viewDouble(sz, scratch);
    const keel::f64 nMin = *keel::min_element(nv.begin(), nv.end());
    const auto fb = internal::lookupFilterBank(wname.toString(), mr);
    const keel::usize lf = fb.lo_d.size();
    if (lf < 2u) {
        throw Error("wmaxlev: filter length must be >= 2", 0, 0, "wmaxlev", "", "numkit:wmaxlev:filter");
    }
    const keel::usize nMinU = (nMin > 0.0) ? keel::as<keel::usize>(nMin) : 0u;
    return Value::scalar(keel::as<keel::f64>(stem::wavelet::wmaxlev(nMinU, lf)), mr);
}

} // namespace numkit::wavelet
