// Wavelet boundary extraction (wkeep) and extension (wextend).

#include "wavelet_internal.hpp"

namespace numkit::wavelet {

namespace {

constexpr const char *kExtendModes[] = {
    "sym", "symh", "symw", "asym", "asymh", "asymw", "sp0", "sp1", "spd", "per", "zpd", "ppd"
};

void readVecShape(const Value &x, keel::usize &rows, keel::usize &cols)
{
    rows = x.dims().rows();
    cols = x.dims().cols();
    if (rows == 0u && cols == 0u) {
        rows = 1u;
        cols = 0u;
    }
}

void outVecShape(bool col, keel::usize outN, keel::usize &outRows, keel::usize &outCols)
{
    if (col) {
        outRows = outN;
        outCols = 1u;
    } else {
        outRows = 1u;
        outCols = outN;
    }
}

bool validKeepLen(keel::f64 n, keel::i64 cap)
{
    return n >= 0.0 && n <= keel::as<keel::f64>(cap) && n == keel::floor(n);
}

stem::wavelet::ExtendMode mapExtendMode(keel::StringRef mode)
{
    if (mode == "sym" || mode == "symh")   return stem::wavelet::ExtendMode::Sym;
    if (mode == "symw")                    return stem::wavelet::ExtendMode::SymW;
    if (mode == "asym" || mode == "asymh") return stem::wavelet::ExtendMode::Asym;
    if (mode == "asymw")                   return stem::wavelet::ExtendMode::AsymW;
    if (mode == "sp0")                     return stem::wavelet::ExtendMode::Sp0;
    if (mode == "sp1" || mode == "spd")    return stem::wavelet::ExtendMode::Sp1;
    if (mode == "per")                     return stem::wavelet::ExtendMode::Per;
    if (mode == "ppd")                     return stem::wavelet::ExtendMode::Ppd;
    return stem::wavelet::ExtendMode::Zpd;
}

stem::wavelet::ExtendSide mapExtendSide(char side)
{
    if (side == 'l') return stem::wavelet::ExtendSide::Left;
    if (side == 'r') return stem::wavelet::ExtendSide::Right;
    return stem::wavelet::ExtendSide::Both;
}

char parseLocChar(char c)
{
    if (c == 'l' || c == 'u') return 'l';
    if (c == 'r' || c == 'd') return 'r';
    if (c == 'n') return 'n';
    return 'b';
}

void parseExtLf(const Value &lf, keel::i64 &lfRows, keel::i64 &lfCols, bool twoDim)
{
    if (lf.type() == ValueType::COMPLEX) {
        throw Error("wextend: input 4 (L) must be a nonnegative integer (got a complex value).",
                    0, 0, "wextend", "", "numkit:wextend:expectedInteger");
    }
    if (lf.isCell() || lf.isStruct() || lf.isChar() || lf.isString()) {
        throw Error("wextend: input 4 (L) must be numeric.",
                    0, 0, "wextend", "", "numkit:wextend:expectedInteger");
    }
    keel::ArenaTemp scratch = keel::get_scratch();
    const auto v = lf.viewDouble(scratch);
    if (v.size() == 2u && twoDim) {
        const keel::f64 a = v[0];
        const keel::f64 b = v[1];
        if (a < 0.0 || b < 0.0) {
            throw Error("wextend: input 4 (L) must be nonnegative.",
                        0, 0, "wextend", "", "numkit:wextend:expectedNonnegative");
        }
        if (a != keel::floor(a) || b != keel::floor(b)) {
            throw Error("wextend: input 4 (L) must be an integer.",
                        0, 0, "wextend", "", "numkit:wextend:expectedInteger");
        }
        lfRows = keel::as<keel::i64>(a);
        lfCols = keel::as<keel::i64>(b);
        return;
    }
    if (v.size() != 1u) {
        throw Error("wextend: input 4 (L) must be a scalar nonnegative integer.",
                    0, 0, "wextend", "", "numkit:wextend:expectedInteger");
    }
    if (v[0] < 0.0) {
        throw Error("wextend: input 4 (L) must be nonnegative.",
                    0, 0, "wextend", "", "numkit:wextend:expectedNonnegative");
    }
    if (v[0] != keel::floor(v[0])) {
        throw Error("wextend: input 4 (L) must be an integer.",
                    0, 0, "wextend", "", "numkit:wextend:expectedInteger");
    }
    lfRows = lfCols = keel::as<keel::i64>(v[0]);
}

} // namespace

Value wkeep(const Value &x, const Value &len, const Value &opt, keel::Allocator *mr)
{
    internal::requireWaveClass(x, "wkeep", "X", 1, internal::WvClasses::AnyWithChar, true);
    if (x.dims().ndim() > 2u) {
        throw Error(keel::format("wkeep: X must be a vector or a 2-D matrix (got a {} array).", internal::shapeOf(x)),
                    0, 0, "wkeep", "", "numkit:wkeep:inputType");
    }
    if (len.isChar() || len.isString()) {
        throw Error(keel::format("wkeep: input 2 (L) must be numeric (got a {} array).", mtypeName(len.type())),
                    0, 0, "wkeep", "", "numkit:wkeep:inputType");
    }

    keel::usize rows = 0u;
    keel::usize cols = 0u;
    readVecShape(x, rows, cols);
    const keel::usize nTotal = rows * cols;
    const bool xIsVec = (rows == 1u) || (cols == 1u);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (len.numel() == 2u) {
        const auto lv = len.viewDouble(scratch);
        keel::i64 rKeep = 0;
        keel::i64 cKeep = 0;
        if (xIsVec) {
            if (cols > 1u || (rows == 1u && cols == 1u)) {
                if (!validKeepLen(lv[1], keel::as<keel::i64>(nTotal))) return x;
                rKeep = 1;
                cKeep = keel::as<keel::i64>(lv[1]);
            } else {
                if (!validKeepLen(lv[0], keel::as<keel::i64>(nTotal))) return x;
                rKeep = keel::as<keel::i64>(lv[0]);
                cKeep = 1;
            }
        } else {
            if (!validKeepLen(lv[0], keel::as<keel::i64>(rows)) ||
                !validKeepLen(lv[1], keel::as<keel::i64>(cols))) {
                return x;
            }
            rKeep = keel::as<keel::i64>(lv[0]);
            cKeep = keel::as<keel::i64>(lv[1]);
        }
        if (rKeep < 0 || cKeep < 0) return x;

        keel::i64 fr1 = 1;
        keel::i64 fc1 = 1;
        if (!opt.isUnset() && !opt.isEmpty() && opt.numel() == 2u) {
            const auto ov = opt.viewDouble(scratch);
            fr1 = keel::as<keel::i64>(ov[0]);
            fc1 = keel::as<keel::i64>(ov[1]);
        } else if (!opt.isUnset() && !opt.isEmpty() && !opt.isChar() && !opt.isString()) {
            throw Error("wkeep: invalid optional argument FIRST (expected 'c', 'l', 'r' or a [firstRow firstCol] pair).",
                        0, 0, "wkeep", "", "numkit:wkeep:opt");
        } else {
            fr1 = keel::as<keel::i64>((rows - keel::as<keel::usize>(rKeep)) / 2u) + 1;
            fc1 = keel::as<keel::i64>((cols - keel::as<keel::usize>(cKeep)) / 2u) + 1;
        }
        if (fr1 < 1 || fc1 < 1 ||
            fr1 + rKeep - 1 > keel::as<keel::i64>(rows) ||
            fc1 + cKeep - 1 > keel::as<keel::i64>(cols)) {
            throw Error("wkeep: requested window is out of range.", 0, 0, "wkeep", "", "numkit:wkeep:range");
        }
        const keel::usize outR = keel::as<keel::usize>(rKeep);
        const keel::usize outC = keel::as<keel::usize>(cKeep);
        const keel::usize firstR = keel::as<keel::usize>(fr1 - 1);
        const keel::usize firstC = keel::as<keel::usize>(fc1 - 1);
        if (x.type() == ValueType::COMPLEX) {
            keel::Array<keel::c64> sub(outR * outC, scratch.allocator());
            stem::wavelet::wkeep_2d_submatrix<keel::c64>(
                keel::MatRef<keel::c64>(x.viewComplex(scratch), rows, cols), firstR, firstC,
                keel::MutMatRef<keel::c64>(sub.as_mut_ref(), outR, outC));
            Value y = Value::fromBuffer(Dims(outR, outC), sub.as_ref(), ValueType::COMPLEX, mr);
            if (x.isSingleComplex()) y.setSingleComplex(true);
            return y;
        }
        keel::Array<keel::f64> sub(outR * outC, scratch.allocator());
        stem::wavelet::wkeep_2d_submatrix<keel::f64>(
            keel::MatRef<keel::f64>(x.viewDouble(scratch), rows, cols), firstR, firstC,
            keel::MutMatRef<keel::f64>(sub.as_mut_ref(), outR, outC));
        return Value::fromBuffer(Dims(outR, outC), sub.as_ref(), x.type(), mr);
    }

    if (len.numel() != 1u) {
        throw Error(keel::format("wkeep: input 2 (L) must be a scalar length or a [R C] pair (got a {} array).",
                                 internal::shapeOf(len)),
                    0, 0, "wkeep", "", "numkit:wkeep:inputType");
    }
    const keel::f64 nD = len.viewDouble(scratch)[0];
    if (!validKeepLen(nD, keel::as<keel::i64>(nTotal))) return x;
    const keel::i64 n = keel::as<keel::i64>(nD);

    keel::i64 start1 = keel::as<keel::i64>((nTotal - keel::as<keel::usize>(n)) / 2u) + 1;
    if (!opt.isUnset() && !opt.isEmpty()) {
        if (opt.isChar() || opt.isString()) {
            const keel::String s = internal::lowerCopy(opt.toString());
            if (s == "c" || s == "central" || s == "centered" || s == "centred") {
                start1 = keel::as<keel::i64>((nTotal - keel::as<keel::usize>(n)) / 2u) + 1;
            } else if (s == "l") {
                start1 = 1;
            } else if (s == "r") {
                start1 = keel::as<keel::i64>(nTotal) - n + 1;
            } else {
                throw Error(keel::format("wkeep: unknown option '{}' (expected 'c', 'l', 'r' or a numeric start)", s),
                            0, 0, "wkeep", "", "numkit:wkeep:opt");
            }
        } else {
            const keel::f64 f = opt.viewDouble(scratch)[0];
            if (f != keel::floor(f)) {
                throw Error("wkeep: optional argument FIRST must be an integer start index.",
                            0, 0, "wkeep", "", "numkit:wkeep:opt");
            }
            start1 = keel::as<keel::i64>(f);
        }
    }
    if (start1 < 1 || start1 + n - 1 > keel::as<keel::i64>(nTotal)) {
        throw Error("wkeep: requested window is out of range.", 0, 0, "wkeep", "", "numkit:wkeep:range");
    }
    keel::usize outR = 0u;
    keel::usize outC = 0u;
    outVecShape(cols == 1u && rows > 1u, keel::as<keel::usize>(n), outR, outC);
    if (n == 0) {
        Value y = (x.type() == ValueType::COMPLEX) ? Value::complexMatrix(outR, outC, mr)
                                                   : Value::matrix(outR, outC, x.type(), mr);
        if (x.type() == ValueType::COMPLEX && x.isSingleComplex()) y.setSingleComplex(true);
        return y;
    }
    return internal::sliceContiguous(x, keel::as<keel::usize>(start1 - 1), outR, outC, mr);
}

Value wextend(const Value &type,
              const Value &modeVal,
              const Value &x,
              const Value &lf,
              const Value &loc,
              keel::Allocator *mr)
{
    if (!modeVal.isChar() && !modeVal.isString()) {
        throw Error("wextend: mode must be a character vector", 0, 0, "wextend", "", "numkit:wextend:mode");
    }
    const keel::String mode = internal::lowerCopy(modeVal.toString());
    if (!keel::any_of(keel::ArrayRef<const char *>(kExtendModes),
                      [&](const char *m) { return mode == m; })) {
        throw Error(keel::format("wextend: unsupported mode '{}'", mode),
                    0, 0, "wextend", "", "numkit:wextend:mode");
    }

    keel::i32 dim = 0;
    bool extRows = true;
    bool extCols = true;
    if (type.isChar() || type.isString()) {
        const keel::String s = internal::lowerCopy(type.toString());
        if (s == "1" || s == "1d")      dim = 1;
        else if (s == "2" || s == "2d") dim = 2;
        else if (s == "ar")             { dim = 2; extRows = true; extCols = false; }
        else if (s == "ac")             { dim = 2; extRows = false; extCols = true; }
        else throw Error("wextend: TYPE must be 1, '1d', 2, '2d', 'ar' or 'ac'",
                         0, 0, "wextend", "", "numkit:wextend:dim");
    } else if (type.numel() == 1u && !type.isCell() && !type.isStruct()) {
        const keel::i32 t = keel::as<keel::i32>(type.toScalar());
        if (t != 1 && t != 2) {
            throw Error("wextend: TYPE must be 1, '1d', 2, '2d', 'ar' or 'ac'",
                        0, 0, "wextend", "", "numkit:wextend:dim");
        }
        dim = t;
    } else {
        throw Error("wextend: TYPE must be 1, '1d', 2, '2d', 'ar' or 'ac'",
                    0, 0, "wextend", "", "numkit:wextend:dim");
    }

    internal::requireWaveClass(x, "wextend", "X", 3, internal::WvClasses::IntWavelet, true);
    if (x.dims().ndim() > 2u) {
        throw Error(keel::format("wextend: X must be a vector or a 2-D matrix (got a {} array).",
                                 internal::shapeOf(x)),
                    0, 0, "wextend", "", "numkit:wextend:inputType");
    }

    keel::i64 lfRows = 0;
    keel::i64 lfCols = 0;
    parseExtLf(lf, lfRows, lfCols, dim == 2);

    const keel::String sideStr = (!loc.isUnset() && (loc.isChar() || loc.isString()))
        ? internal::lowerCopy(loc.toString())
        : keel::String("b");
    char sideRows = 'b';
    char sideCols = 'b';
    if (sideStr.size() >= 2u && dim == 2) {
        sideRows = parseLocChar(sideStr[0]);
        sideCols = parseLocChar(sideStr[1]);
    } else if (!sideStr.empty()) {
        sideRows = sideCols = parseLocChar(sideStr[0]);
    }
    if (sideRows == 'n' && sideCols == 'n') return x;

    keel::usize rows = 0u;
    keel::usize cols = 0u;
    readVecShape(x, rows, cols);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto modeEnum = mapExtendMode(mode);

    if (dim == 1) {
        const bool col = (cols == 1u && rows > 1u);
        const auto sideEnum = mapExtendSide(sideRows);
        keel::usize outR = 0u;
        keel::usize outC = 0u;
        if (x.isComplex()) {
            auto ext = stem::wavelet::wextend_1d(x.viewComplex(scratch), lfRows, sideEnum,
                                                 modeEnum, scratch.allocator());
            outVecShape(col, ext->size(), outR, outC);
            Value y = Value::fromBuffer(Dims(outR, outC), ext->as_ref(), ValueType::COMPLEX, mr);
            if (x.isSingleComplex()) y.setSingleComplex(true);
            return y;
        }
        auto ext = stem::wavelet::wextend_1d(x.viewDouble(scratch), lfRows, sideEnum,
                                             modeEnum, scratch.allocator());
        outVecShape(col, ext->size(), outR, outC);
        return Value::fromBuffer(Dims(outR, outC), ext->as_ref(), x.type(), mr);
    }

    const bool doExtR = extRows && (sideRows != 'n');
    const bool doExtC = extCols && (sideCols != 'n');
    const auto sideREnum = mapExtendSide(sideRows == 'n' ? 'b' : sideRows);
    const auto sideCEnum = mapExtendSide(sideCols == 'n' ? 'b' : sideCols);
    if (x.isComplex()) {
        auto ext = stem::wavelet::wextend_2d(
            keel::MatRef<keel::c64>(x.viewComplex(scratch), rows, cols),
            doExtR ? lfRows : 0, doExtC ? lfCols : 0, doExtR, doExtC,
            sideREnum, sideCEnum, modeEnum, scratch.allocator());
        Value y = Value::fromBuffer(Dims(ext->rows, ext->cols), ext->data.as_ref(), ValueType::COMPLEX, mr);
        if (x.isSingleComplex()) y.setSingleComplex(true);
        return y;
    }
    auto ext = stem::wavelet::wextend_2d(
        keel::MatRef<keel::f64>(x.viewDouble(scratch), rows, cols),
        doExtR ? lfRows : 0, doExtC ? lfCols : 0, doExtR, doExtC,
        sideREnum, sideCEnum, modeEnum, scratch.allocator());
    return Value::fromBuffer(Dims(ext->rows, ext->cols), ext->data.as_ref(), x.type(), mr);
}

} // namespace numkit::wavelet
