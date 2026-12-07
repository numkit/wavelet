// Continuous wavelet shapes, center frequency, scal2frq, and analytic CWT.

#include "wavelet_internal.hpp"

#include <keel/number.h>

namespace numkit::wavelet {

namespace {

keel::usize parseGridCount(const char *fn, const Value &nVal)
{
    const keel::f64 nd = nVal.toScalar();
    if (!keel::is_finite(nd) || !(nd >= 0.0) || nd > 1073741824.0) {
        throw Error(keel::format("{}: N must be a finite non-negative number", fn),
                    0, 0, fn, "", "numkit:wav:N");
    }
    return keel::as<keel::usize>(nd);
}

keel::i32 parseGaussOrder(const Value &arg, const char *prefix, const char *fn)
{
    if (arg.isChar() || arg.isString()) {
        const keel::String s = internal::lowerCopy(arg.toString());
        const keel::StringRef pref(prefix);
        if (s.size() <= pref.size() || !s.starts_with(pref)) {
            throw Error(keel::format("{}: bad wname '{}' (expected {}N)", fn, s, prefix),
                        0, 0, fn, "", "numkit:wname");
        }
        const auto parsed = keel::parse_i64(s.substr(pref.size()), 10);
        if (!parsed.is_ok() || parsed.value() < keel::Limits<keel::i32>::kMin ||
            parsed.value() > keel::Limits<keel::i32>::kMax) {
            throw Error(keel::format("{}: bad wname '{}' (cannot parse order N)", fn, s),
                        0, 0, fn, "", "numkit:wname");
        }
        return keel::as<keel::i32>(parsed.value());
    }
    return argcheck::expectedInteger(
        argcheck::expectedReal(arg, 1, "order", "gauswavf"), 1, "order", "gauswavf");
}

template <typename Fn>
void emitShapeGridReal(const char *fn,
                       const Value &lbVal,
                       const Value &ubVal,
                       const Value &nVal,
                       keel::MutArrayRef<Value> outs,
                       keel::Allocator *mr,
                       Fn &&kernel)
{
    const keel::f64 lb = lbVal.toScalar();
    const keel::f64 ub = ubVal.toScalar();
    const keel::usize n = parseGridCount(fn, nVal);
    Value xv = Value::matrix(1u, n, ValueType::DOUBLE, mr);
    Value pv = Value::matrix(1u, n, ValueType::DOUBLE, mr);
    if (n > 0u) {
        (void)kernel(lb, ub, keel::MutArrayRef<keel::f64>(pv.doubleDataMut(), n),
                     keel::MutArrayRef<keel::f64>(xv.doubleDataMut(), n));
    }
    Value::fillOutputs(outs, 2u, [&](keel::usize idx) { return (idx == 0u) ? pv : xv; });
}

} // namespace

void mexihat(const Value &lb, const Value &ub, const Value &n,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitShapeGridReal("mexihat", lb, ub, n, outs, mr,
                      [](keel::f64 a, keel::f64 b, keel::MutArrayRef<keel::f64> p, keel::MutArrayRef<keel::f64> x) {
                          return stem::wavelet::mexihat(a, b, p, x);
                      });
}

void morlet(const Value &lb, const Value &ub, const Value &n,
            keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    emitShapeGridReal("morlet", lb, ub, n, outs, mr,
                      [](keel::f64 a, keel::f64 b, keel::MutArrayRef<keel::f64> p, keel::MutArrayRef<keel::f64> x) {
                          return stem::wavelet::morlet(a, b, p, x);
                      });
}

Value meyeraux(const Value &x, keel::Allocator *mr)
{
    internal::requireNonempty(x, "meyeraux", "X", 1);
    internal::requireWaveClass(x, "meyeraux", "X", 1, internal::WvClasses::FloatOnly);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> tmp(x.numel(), scratch.allocator());
    (void)stem::wavelet::meyeraux(x.viewDouble(scratch), tmp.as_mut_ref());
    return Value::fromBuffer(x.dims(), tmp.as_ref(), x.type(), mr);
}

void shanwavf(const Value &lbVal, const Value &ubVal, const Value &nVal,
              const Value &fbVal, const Value &fcVal,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 lb = lbVal.toScalar();
    const keel::f64 ub = ubVal.toScalar();
    const keel::usize n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nVal, 3, "N", "shanwavf"), 3, "N", "shanwavf"));
    const keel::f64 fb = fbVal.toScalar();
    const keel::f64 fc = fcVal.toScalar();
    if (!(fb > 0.0) || !keel::is_finite(fb)) {
        throw Error("shanwavf: bandwidth FB must be positive and finite", 0, 0, "shanwavf", "", "numkit:shanwavf:fb");
    }
    if (!(fc > 0.0) || !keel::is_finite(fc)) {
        throw Error("shanwavf: center frequency FC must be positive and finite", 0, 0, "shanwavf", "", "numkit:shanwavf:fc");
    }
    Value xv = Value::matrix(1u, n, ValueType::DOUBLE, mr);
    Value pv = Value::matrix(1u, n, ValueType::COMPLEX, mr);
    if (n > 0u) {
        (void)stem::wavelet::shanwavf(lb, ub, fb, fc, keel::MutArrayRef<keel::c64>(pv.complexDataMut(), n),
                                      keel::MutArrayRef<keel::f64>(xv.doubleDataMut(), n));
    }
    Value::fillOutputs(outs, 2u, [&](keel::usize idx) { return (idx == 0u) ? pv : xv; });
}

void cmorwavf(const Value &lbVal, const Value &ubVal, const Value &nVal,
              const Value &fbVal, const Value &fcVal,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 lb = lbVal.toScalar();
    const keel::f64 ub = ubVal.toScalar();
    const keel::usize n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nVal, 3, "N", "cmorwavf"), 3, "N", "cmorwavf"));
    const keel::f64 fb = fbVal.isUnset() ? 1.0 : fbVal.toScalar();
    const keel::f64 fc = fcVal.isUnset() ? 1.0 : fcVal.toScalar();
    if (!(fb > 0.0) || !keel::is_finite(fb)) {
        throw Error("cmorwavf: bandwidth FB must be positive and finite", 0, 0, "cmorwavf", "", "numkit:cmorwavf:fb");
    }
    if (!(fc > 0.0) || !keel::is_finite(fc)) {
        throw Error("cmorwavf: center frequency FC must be positive and finite", 0, 0, "cmorwavf", "", "numkit:cmorwavf:fc");
    }
    Value xv = Value::matrix(1u, n, ValueType::DOUBLE, mr);
    Value pv = Value::matrix(1u, n, ValueType::COMPLEX, mr);
    if (n > 0u) {
        (void)stem::wavelet::cmorwavf(lb, ub, fb, fc, keel::MutArrayRef<keel::c64>(pv.complexDataMut(), n),
                                      keel::MutArrayRef<keel::f64>(xv.doubleDataMut(), n));
    }
    Value::fillOutputs(outs, 2u, [&](keel::usize idx) { return (idx == 0u) ? pv : xv; });
}

void fbspwavf(const Value &lbVal, const Value &ubVal, const Value &nVal,
              const Value &mVal, const Value &fbVal, const Value &fcVal,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 lb = lbVal.toScalar();
    const keel::f64 ub = ubVal.toScalar();
    const keel::usize n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nVal, 3, "N", "fbspwavf"), 3, "N", "fbspwavf"));
    const keel::i32 m = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(mVal, 4, "m", "fbspwavf"), 4, "m", "fbspwavf");
    const keel::f64 fb = fbVal.toScalar();
    const keel::f64 fc = fcVal.toScalar();
    if (!(fb > 0.0) || !keel::is_finite(fb)) {
        throw Error("fbspwavf: bandwidth FB must be positive and finite", 0, 0, "fbspwavf", "", "numkit:fbspwavf:fb");
    }
    if (!(fc > 0.0) || !keel::is_finite(fc)) {
        throw Error("fbspwavf: center frequency FC must be positive and finite", 0, 0, "fbspwavf", "", "numkit:fbspwavf:fc");
    }
    Value xv = Value::matrix(1u, n, ValueType::DOUBLE, mr);
    Value pv = Value::matrix(1u, n, ValueType::COMPLEX, mr);
    if (n > 0u) {
        (void)stem::wavelet::fbspwavf(lb, ub, m, fb, fc, keel::MutArrayRef<keel::c64>(pv.complexDataMut(), n),
                                      keel::MutArrayRef<keel::f64>(xv.doubleDataMut(), n));
    }
    Value::fillOutputs(outs, 2u, [&](keel::usize idx) { return (idx == 0u) ? pv : xv; });
}

void gauswavf(const Value &lbVal, const Value &ubVal, const Value &nVal, const Value &pVal,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 lb = lbVal.toScalar();
    const keel::f64 ub = ubVal.toScalar();
    const keel::usize n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nVal, 3, "N", "gauswavf"), 3, "N", "gauswavf"));
    const keel::i32 p = pVal.isUnset() ? 1 : parseGaussOrder(pVal, "gaus", "gauswavf");
    if (p < 1) throw Error("gauswavf: derivative order p must be >= 1", 0, 0, "gauswavf", "", "numkit:gauswavf:p");
    Value xv = Value::matrix(1u, n, ValueType::DOUBLE, mr);
    Value pv = Value::matrix(1u, n, ValueType::DOUBLE, mr);
    if (n > 0u) {
        (void)stem::wavelet::gauswavf(lb, ub, p, keel::MutArrayRef<keel::f64>(pv.doubleDataMut(), n),
                                      keel::MutArrayRef<keel::f64>(xv.doubleDataMut(), n));
    }
    Value::fillOutputs(outs, 2u, [&](keel::usize idx) { return (idx == 0u) ? pv : xv; });
}

void cgauwavf(const Value &lbVal, const Value &ubVal, const Value &nVal, const Value &pVal,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    const keel::f64 lb = lbVal.toScalar();
    const keel::f64 ub = ubVal.toScalar();
    const keel::usize n = keel::as<keel::usize>(argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nVal, 3, "N", "cgauwavf"), 3, "N", "cgauwavf"));
    const keel::i32 p = pVal.isUnset() ? 1 : parseGaussOrder(pVal, "cgau", "cgauwavf");
    if (p < 1) throw Error("cgauwavf: derivative order p must be >= 1", 0, 0, "cgauwavf", "", "numkit:cgauwavf:p");
    Value xv = Value::matrix(1u, n, ValueType::DOUBLE, mr);
    Value pv = Value::matrix(1u, n, ValueType::COMPLEX, mr);
    if (n > 0u) {
        (void)stem::wavelet::cgauwavf(lb, ub, p, keel::MutArrayRef<keel::c64>(pv.complexDataMut(), n),
                                      keel::MutArrayRef<keel::f64>(xv.doubleDataMut(), n), mr);
    }
    Value::fillOutputs(outs, 2u, [&](keel::usize idx) { return (idx == 0u) ? pv : xv; });
}

void centfrq(const Value &wnameVal, const Value &iterVal, const Value &flagVal,
             keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!wnameVal.isChar() && !wnameVal.isString()) {
        throw Error("centfrq: WNAME must be a string or char vector", 0, 0, "centfrq", "", "numkit:centfrq:invalidWavelet");
    }
    const keel::String wname = wnameVal.toString();
    if (wname.empty()) {
        throw Error("centfrq: wavelet name must be a non-empty string", 0, 0, "centfrq", "", "numkit:centfrq:invalidWavelet");
    }
    const keel::i32 iter = (!iterVal.isUnset() && !iterVal.isEmpty())
        ? argcheck::expectedPositiveInteger(argcheck::expectedReal(iterVal, 2, "ITER", "centfrq"),
                                            2, "ITER", "centfrq")
        : 8;
    if (iter < 1 || iter > 20) {
        throw Error(keel::format("centfrq: ITER must be a positive integer in 1..20 (got {})", iter),
                    0, 0, "centfrq", "", "numkit:centfrq:invalidIter");
    }
    bool withRecfreq = false;
    if (!flagVal.isUnset()) {
        if (!flagVal.isChar() && !flagVal.isString()) {
            throw Error("centfrq: third argument must be 'plot'", 0, 0, "centfrq", "", "numkit:centfrq:invalidPlotArg");
        }
        withRecfreq = true;
    }
    auto rRes = stem::wavelet::centfrq(wname, iter, withRecfreq, mr);
    if (!rRes.is_ok()) {
        throw Error(keel::format("centfrq: invalid or unsupported wavelet '{}'", wname),
                    0, 0, "centfrq", "", "numkit:centfrq:invalidWavelet");
    }
    const auto &r = *rRes;
    Value recfreq = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    if (withRecfreq) {
        recfreq = r.is_complex
            ? Value::fromBuffer(Dims(1u, r.recfreq_cplx.size()), r.recfreq_cplx.as_ref(), ValueType::COMPLEX, mr)
            : internal::rowFromReal(r.recfreq_real.as_ref(), ValueType::DOUBLE, mr);
    }
    Value::fillOutputs(outs, 3u, [&](keel::usize idx) {
        if (idx == 0u) return Value::scalar(r.freq, mr);
        if (idx == 1u) return internal::rowFromReal(r.xval.as_ref(), ValueType::DOUBLE, mr);
        return recfreq;
    });
}

Value scal2frq(const Value &a, const Value &wnameVal, const Value &deltaVal, keel::Allocator *mr)
{
    if (!wnameVal.isChar() && !wnameVal.isString()) {
        throw Error("scal2frq: WNAME must be a string or char vector", 0, 0, "scal2frq", "", "numkit:scal2frq:invalidWavelet");
    }
    const keel::String wname = wnameVal.toString();
    internal::requireNonempty(a, "scal2frq", "A", 1);
    if (a.type() != ValueType::DOUBLE && a.type() != ValueType::SINGLE) {
        throw Error("scal2frq: A must be a real double or single vector", 0, 0, "scal2frq", "", "numkit:scal2frq:invalidScales");
    }
    const auto &dm = a.dims();
    if (dm.ndims() > 2u || (dm.rows() != 1u && dm.cols() != 1u)) {
        throw Error("scal2frq: A must be a 1-D vector of positive scales", 0, 0, "scal2frq", "", "numkit:scal2frq:invalidScales");
    }
    const keel::f64 delta = (!deltaVal.isUnset() && !deltaVal.isEmpty())
        ? argcheck::expectedReal(deltaVal, 3, "DELTA", "scal2frq")
        : 1.0;
    if (wname.empty()) throw Error("scal2frq: wavelet name must be a non-empty string", 0, 0, "scal2frq", "", "numkit:scal2frq:invalidWavelet");
    if (!keel::is_finite(delta) || delta <= 0.0) {
        throw Error("scal2frq: sampling period DELTA must be finite and positive", 0, 0, "scal2frq", "", "numkit:scal2frq:invalidDelta");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto sRes = stem::wavelet::scal2frq(a.viewDouble(scratch), wname, delta, scratch.allocator());
    if (!sRes.is_ok()) {
        if (sRes.error().code == keel::ErrorCode::NotFound) {
            throw Error(keel::format("centfrq: invalid or unsupported wavelet '{}'", wname),
                        0, 0, "centfrq", "", "numkit:centfrq:invalidWavelet");
        }
        throw Error("scal2frq: all scales in A must be finite and positive",
                    0, 0, "scal2frq", "", "numkit:scal2frq:invalidScales");
    }
    return Value::fromBuffer(dm, sRes->as_ref(), a.type(), mr);
}

void cwt(const Value &x,
         keel::ArrayRef<Value> opts,
         keel::MutArrayRef<Value> outs,
         keel::Allocator *mr)
{
    argcheck::checkNargin(1u + opts.size(), 1u, 13u, "cwt");
    if (!x.isNumeric() || x.isComplex()) {
        throw Error("cwt: X must be a real numeric vector", 0, 0, "cwt", "", "numkit:cwt:expectedReal");
    }
    if (x.dims().ndims() > 2u || (x.dims().rows() > 1u && x.dims().cols() > 1u) || x.numel() < 4u) {
        throw Error("cwt: X must be a 1-D vector with at least 4 samples", 0, 0, "cwt", "", "numkit:cwt:expectedVector");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    if (!stem::wavelet::all_finite(xv)) {
        throw Error("cwt: X must be finite", 0, 0, "cwt", "", "numkit:cwt:expectedFinite");
    }

    stem::wavelet::CwtWavelet wkind = stem::wavelet::CwtWavelet::Morse;
    static constexpr argcheck::EnumChoice<stem::wavelet::CwtWavelet> kCwtWavelets[] = {
        {"morse", stem::wavelet::CwtWavelet::Morse},
        {"amor",  stem::wavelet::CwtWavelet::Amor},
        {"bump",  stem::wavelet::CwtWavelet::Bump},
    };
    keel::f64 fs = 1.0;
    keel::i32 voicesPerOctave = 10;
    keel::f64 timeBandwidth = 60.0;
    keel::f64 gamma = 3.0;
    bool extendSignal = true;
    keel::f64 fmin = 0.0;
    keel::f64 fmax = 0.0;

    argcheck::ArgParser parser(opts, "cwt", 2u);
    (void)parser.tryPositionalEnum(wkind, kCwtWavelets, "WAVELET", false);
    if (parser.hasMore() && (parser.peek().isChar() || parser.peek().isString()) &&
        parser.remaining() % 2u == 1u) {
        const keel::String raw = parser.peek().toString();
        throw Error(keel::format("cwt: WAVELET must be 'morse', 'amor', or 'bump' (got '{}')", raw),
                    0, 0, "cwt", "", "numkit:cwt:invalidWavelet");
    }
    (void)parser.optionalPositionalReal(fs, "FS");
    parser.parse(
        argcheck::optInt(voicesPerOctave, "VoicesPerOctave", 1.0, 48.0).tag("invalidVoicesPerOctave"),
        argcheck::optReal(timeBandwidth, "TimeBandwidth").tag("invalidTimeBandwidth"),
        argcheck::optCustom("WaveletParameters", [&](const Value &val, keel::i32, keel::StringRef) {
            if (!val.isNumeric() || val.isComplex() || val.numel() != 2u) {
                throw Error("cwt: WaveletParameters must be a 2-element real vector [gamma, TimeBandwidth]",
                            0, 0, "cwt", "", "numkit:cwt:invalidWaveletParameters");
            }
            const auto v = val.viewDouble(scratch);
            gamma = v[0];
            timeBandwidth = v[1];
            if (!keel::is_finite(gamma) || !keel::is_finite(timeBandwidth)) {
                throw Error("cwt: WaveletParameters elements must be finite",
                            0, 0, "cwt", "", "numkit:cwt:invalidWaveletParameters");
            }
        }),
        argcheck::optBool(extendSignal, "ExtendSignal").tag("invalidExtendSignal"),
        argcheck::optPair(fmin, fmax, "FrequencyLimits").positive().ordered().tag("invalidFrequencyLimits")
    );

    if (!(fs > 0.0) || !keel::is_finite(fs)) {
        throw Error("cwt: FS must be a positive finite scalar", 0, 0, "cwt", "", "numkit:cwt:invalidFs");
    }
    if (wkind == stem::wavelet::CwtWavelet::Morse) {
        if (!(gamma > 0.0) || !keel::is_finite(gamma)) {
            throw Error("cwt: gamma must be positive and finite", 0, 0, "cwt", "", "numkit:cwt:invalidGamma");
        }
        if (!(timeBandwidth > gamma) || timeBandwidth > 40.0 * gamma || !keel::is_finite(timeBandwidth)) {
            throw Error("cwt: TimeBandwidth must be in (gamma, 40*gamma]",
                        0, 0, "cwt", "", "numkit:cwt:invalidTimeBandwidth");
        }
    }

    stem::wavelet::CwtOptions cwtOpts;
    cwtOpts.wavelet = wkind;
    cwtOpts.voices_per_octave = voicesPerOctave;
    cwtOpts.time_bandwidth = timeBandwidth;
    cwtOpts.gamma = gamma;
    cwtOpts.extend_signal = extendSignal;
    cwtOpts.fmin = fmin;
    cwtOpts.fmax = fmax;

    auto rRes = stem::wavelet::cwt(xv, fs, cwtOpts, mr);
    if (!rRes.is_ok()) {
        throw Error("cwt: failed to compute continuous wavelet transform", 0, 0, "cwt", "", "numkit:cwt:failed");
    }
    const ValueType outType = (x.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;
    Value::fillOutputs(outs, 3u, [&](keel::usize idx) {
        if (idx == 0u) return Value::fromBuffer(Dims(rRes->num_scales, rRes->num_samples), rRes->cfs.as_ref(), ValueType::COMPLEX, mr);
        if (idx == 1u) return Value::fromBuffer(Dims(rRes->num_scales, 1u), rRes->freqs.as_ref(), outType, mr);
        return Value::fromBuffer(Dims(rRes->num_samples, 1u), rRes->coi.as_ref(), outType, mr);
    });
}

} // namespace numkit::wavelet
