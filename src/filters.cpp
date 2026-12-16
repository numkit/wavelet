// Filter banks & wavelet family scaling helpers.

#include "wavelet_internal.hpp"
#include <keel/core.h>
#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::wavelet {

namespace {

void checkWfiltersKind(keel::StringRef kind)
{
    if (!kind.empty() && kind != "all" && kind != "d" && kind != "r" && kind != "l" && kind != "h") {
        throw Error(keel::format("wfilters: unknown kind '{}' (expected 'd', 'r', 'l' or 'h')", kind),
                    0, 0, "wfilters", "", "numkit:wfilters:kind");
    }
}

Value familyScalingFilter(const Value &wnameVal,
                          keel::StringRef fn,
                          keel::StringRef prefix,
                          bool allowHaar,
                          keel::Allocator *mr)
{
    const keel::String name = internal::parseWaveletNameArg(wnameVal, fn);
    const bool ok = name.starts_with(prefix) || (allowHaar && name == "haar");
    if (!ok) {
        const keel::StringRef expected = allowHaar ? "'haar' or 'dbN'"
                                                   : (prefix == "coif" ? "'coifK'" : "'symN'");
        throw Error(keel::format("{}: name must be {} (got '{}')", fn, expected, name),
                    0, 0, fn, "", keel::format("numkit:{}:name", fn));
    }
    auto res = stem::wavelet::scaling_filter(name, mr);
    if (!res.is_ok()) {
        throw Error(keel::format("wfilters: unsupported wavelet name '{}' "
                                 "(try haar, db1..db10, sym2..sym10, coif1..coif5, "
                                 "bior1.1..bior6.8, rbio1.1..rbio6.8)",
                                 name),
                    0, 0, "wfilters", "", "numkit:wfilters:name");
    }
    return internal::rowFromReal(res->as_ref(), ValueType::DOUBLE, mr);
}

} // namespace

void wfilters(const Value &wname,
              const Value &type,
              keel::MutArrayRef<Value> outs,
              keel::Allocator *mr)
{
    const keel::String name = internal::argString(wname, "wavelet: expected a string argument");
    const keel::String kind = type.isUnset() ? keel::String()
                                             : internal::argString(type, "wavelet: expected a string argument");
    checkWfiltersKind(kind);
    const stem::wavelet::FilterBank fb = internal::lookupFilterBank(name, mr);

    if (kind.empty() || kind == "all") {
        const Value rows[4] = {
            internal::rowFromReal(fb.lo_d.as_ref(), ValueType::DOUBLE, mr),
            internal::rowFromReal(fb.hi_d.as_ref(), ValueType::DOUBLE, mr),
            internal::rowFromReal(fb.lo_r.as_ref(), ValueType::DOUBLE, mr),
            internal::rowFromReal(fb.hi_r.as_ref(), ValueType::DOUBLE, mr),
        };
        fillOutputs(outs, 4u, [&](keel::usize idx) { return rows[idx]; });
        return;
    }

    const keel::ArrayRef<keel::f64> first =
        (kind == "d" || kind == "l") ? fb.lo_d.as_ref()
        : (kind == "r")              ? fb.lo_r.as_ref()
                                     : fb.hi_d.as_ref();
    const keel::ArrayRef<keel::f64> second =
        (kind == "d")   ? fb.hi_d.as_ref()
        : (kind == "r") ? fb.hi_r.as_ref()
        : (kind == "l") ? fb.lo_r.as_ref()
                        : fb.hi_r.as_ref();
    if (outs.size() > 2u) {
        argcheck::checkNargout(outs.size(), 2u, "wfilters");
    }
    const Value pair[2] = {
        internal::rowFromReal(first, ValueType::DOUBLE, mr),
        internal::rowFromReal(second, ValueType::DOUBLE, mr),
    };
    if (outs.size() == 2u) {
        outs[0] = pair[0];
        outs[1] = pair[1];
    } else if (!outs.empty()) {
        outs[0] = vertcat(keel::ArrayRef<Value>(pair, 2u), mr);
    }
}

void orthfilt(const Value &w,
              keel::MutArrayRef<Value> outs,
              keel::Allocator *mr)
{
    if (w.numel() == 0u) {
        throw Error("orthfilt: scaling filter must be non-empty",
                    0, 0, "orthfilt", "", "numkit:orthfilt:empty");
    }
    const bool isCol = internal::isColVec(w);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto fbRes = stem::wavelet::orthfilt(coerce::viewDouble(w, scratch), mr);
    if (!fbRes.is_ok()) {
        throw Error("orthfilt: scaling filter sum must be finite and non-zero",
                    0, 0, "orthfilt", "", "numkit:orthfilt:sum");
    }
    const stem::wavelet::FilterBank &fb = *fbRes;
    const Value quad[4] = {
        internal::vecFromReal(fb.lo_d.as_ref(), isCol, ValueType::DOUBLE, mr),
        internal::vecFromReal(fb.hi_d.as_ref(), isCol, ValueType::DOUBLE, mr),
        internal::vecFromReal(fb.lo_r.as_ref(), isCol, ValueType::DOUBLE, mr),
        internal::vecFromReal(fb.hi_r.as_ref(), isCol, ValueType::DOUBLE, mr),
    };
    fillOutputs(outs, 4u, [&](keel::usize idx) { return quad[idx]; });
}

Value qmf(const Value &x, const Value &p, keel::Allocator *mr)
{
    const keel::i32 parity = p.isUnset()
        ? 0
        : argcheck::expectedInteger(argcheck::expectedReal(p, 2, "p", "qmf"), 2, "p", "qmf");
    keel::usize rows = x.dims().rows();
    keel::usize cols = x.dims().cols();
    if (rows == 0u && cols == 0u) {
        rows = 1u;
        cols = 0u;
    }
    const keel::usize n = rows * cols;
    Value y = Value::matrix(rows, cols, ValueType::DOUBLE, mr);
    if (n == 0u) return y;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::discard(stem::wavelet::qmf(coerce::viewDouble(x, scratch), parity,
                             keel::MutArrayRef<keel::f64>(y.dataMut<keel::f64>(), n)));
    return y;
}

Value wrev(const Value &x, keel::Allocator *mr)
{
    internal::requireWaveClass(x, "wrev", "X", 1, internal::WvClasses::AnyWithChar, true);
    if (x.numel() == 0u) {
        keel::usize rows = x.dims().rows();
        keel::usize cols = x.dims().cols();
        if (rows == 0u && cols == 0u) {
            rows = 1u;
            cols = 0u;
        }
        return Value::matrix(rows, cols, x.type(), mr);
    }
    return flip(x, 0, mr);
}

Value dbwavf(const Value &wname, keel::Allocator *mr)
{
    return familyScalingFilter(wname, "dbwavf", "db", true, mr);
}

Value coifwavf(const Value &wname, keel::Allocator *mr)
{
    return familyScalingFilter(wname, "coifwavf", "coif", false, mr);
}

Value symwavf(const Value &wname, keel::Allocator *mr)
{
    return familyScalingFilter(wname, "symwavf", "sym", false, mr);
}

} // namespace numkit::wavelet
