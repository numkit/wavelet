// Denoising, thresholding, noise estimation, entropy, and wavelet packet trees.

#include "wavelet_internal.hpp"
#include <keel/core.h>
#include <numkit/value/datatypes.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::wavelet {

namespace {

stem::wavelet::EntropyKind parseEntropyKind(keel::StringRef type, keel::f64 param)
{
    const keel::String t = internal::lowerCopy(type);
    if (t == "norm") {
        if (param < 1.0) {
            throw Error("wentropy: 'norm' exponent P must be >= 1",
                        0, 0, "wentropy", "", "numkit:wentropy:norm");
        }
        return stem::wavelet::EntropyKind::Norm;
    }
    if (t == "shannon")                        return stem::wavelet::EntropyKind::Shannon;
    if (t == "log energy" || t == "logenergy") return stem::wavelet::EntropyKind::LogEnergy;
    if (t == "threshold")                      return stem::wavelet::EntropyKind::Threshold;
    if (t == "sure")                           return stem::wavelet::EntropyKind::Sure;
    throw Error(keel::format("wentropy: unknown type '{}' (shannon / log energy / threshold / sure / norm)",
                             type),
                0, 0, "wentropy", "", "numkit:wentropy:type");
}

void checkWpTree(const Value &tree, keel::StringRef fn)
{
    if (!tree.isStruct() || !structs::hasField(tree, "nodes") || !structs::hasField(tree, "isLeaf") ||
        !structs::hasField(tree, "wname") || !structs::hasField(tree, "depth")) {
        throw Error(keel::format("{}: T must be a wavelet packet tree struct from wpdec", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidTree", fn));
    }
}

keel::usize parseWpNode(const Value &node, keel::StringRef fn)
{
    if (!node.isNumeric() || node.isComplex() || node.isEmpty()) {
        throw Error(keel::format("{}: NODE must be a non-negative integer or [depth, pos] pair", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidNode", fn));
    }
    keel::ArenaTemp scratch = keel::get_scratch();
    const auto nv = coerce::viewDouble(node, scratch);
    if (nv.size() == 1u) {
        const keel::f64 v = nv[0];
        if (!keel::is_finite(v) || v < 0.0 || keel::floor(v) != v) {
            throw Error(keel::format("{}: NODE index must be a non-negative integer", fn),
                        0, 0, fn, "", keel::format("numkit:{}:invalidNode", fn));
        }
        return keel::as<keel::usize>(v);
    }
    if (nv.size() == 2u) {
        const keel::f64 d = nv[0];
        const keel::f64 p = nv[1];
        if (!keel::is_finite(d) || d < 0.0 || keel::floor(d) != d || d > 20.0 ||
            !keel::is_finite(p) || p < 0.0 || keel::floor(p) != p) {
            throw Error(keel::format("{}: [depth, pos] must be non-negative integers", fn),
                        0, 0, fn, "", keel::format("numkit:{}:invalidNode", fn));
        }
        const keel::usize depth = keel::as<keel::usize>(d);
        const keel::usize pos = keel::as<keel::usize>(p);
        const keel::usize levelStart = (1ULL << depth) - 1u;
        if (pos >= (1ULL << depth)) {
            throw Error(keel::format("{}: position out of range for depth", fn),
                        0, 0, fn, "", keel::format("numkit:{}:invalidNode", fn));
        }
        return levelStart + pos;
    }
    throw Error(keel::format("{}: NODE must be a scalar index or 2-element [depth, pos] vector", fn),
                0, 0, fn, "", keel::format("numkit:{}:invalidNode", fn));
}

Value wpTreeToValue(const stem::wavelet::WpTree &wt,
                    keel::StringRef wname,
                    keel::StringRef entName,
                    keel::f64 entPar,
                    bool isCol,
                    keel::Allocator *mr)
{
    const keel::usize totalNodes = wt.nodes.size();
    Value nodes = cells::fromGrid(1u, totalNodes, mr, [&](keel::usize, keel::usize k) {
        if (wt.has_node[k] == 0u) return Value();
        const Dims dims = isCol ? Dims(wt.nodes[k].size(), 1u) : Dims(1u, wt.nodes[k].size());
        return fromBuffer(dims, wt.nodes[k].as_ref(), ValueType::DOUBLE, mr);
    });
    Value isLeaf = fromBuffer(Dims(1u, totalNodes), wt.is_leaf.as_ref(), ValueType::DOUBLE, mr);
    Value entropy = fromBuffer(Dims(1u, totalNodes), wt.entropy.as_ref(), ValueType::DOUBLE, mr);

    Value t = structs::create(mr);
    structs::setFieldAll(t, "order", Value::scalar(2.0, mr));
    structs::setFieldAll(t, "depth", Value::scalar(keel::as<keel::f64>(wt.depth), mr));
    structs::setFieldAll(t, "wname", Value::fromString(wname, mr));
    structs::setFieldAll(t, "entName", Value::fromString(entName, mr));
    structs::setFieldAll(t, "entPar", Value::scalar(entPar, mr));
    structs::setFieldAll(t, "isColumn", Value::logicalScalar(isCol, mr));
    structs::setFieldAll(t, "nodes", keel::move(nodes));
    structs::setFieldAll(t, "isLeaf", keel::move(isLeaf));
    structs::setFieldAll(t, "entropy", keel::move(entropy));
    return t;
}

stem::wavelet::WpTree valueToWpTree(const Value &treeVal, keel::Allocator *alloc)
{
    const Value &nodesVal = structs::field(treeVal, "nodes");
    const Value &leafVal = structs::field(treeVal, "isLeaf");
    const Value &entVal = structs::field(treeVal, "entropy");
    const keel::usize nNodes = nodesVal.numel();

    stem::wavelet::WpTree wt(alloc);
    wt.depth = keel::as<keel::i32>(structs::field(treeVal, "depth").toScalar());
    wt.nodes.resize(nNodes);
    wt.has_node.assign(nNodes, keel::as<keel::u8>(0u));
    wt.is_leaf = coerce::toDoubleArray(leafVal, alloc);
    wt.entropy = coerce::toDoubleArray(entVal, alloc);

    cells::forEach(nodesVal, [&](keel::usize idx, const Value &elem) {
        if (!elem.isEmpty()) {
            wt.nodes[idx] = coerce::toDoubleArray(elem, alloc);
            wt.has_node[idx] = keel::as<keel::u8>(1u);
        }
    });
    return wt;
}

} // namespace

Value wthresh(const Value &x, const Value &sorhVal, const Value &t, keel::Allocator *mr)
{
    internal::requireWaveClass(x, "wthresh", "X", 1, internal::WvClasses::FloatOnly, true);
    const keel::String sorh = internal::argString(sorhVal);
    const bool hard = sorh.equals_ignore_ascii_case("h");
    const bool soft = sorh.equals_ignore_ascii_case("s");
    if (!hard && !soft) {
        throw Error(keel::format("wthresh: SORH must be 's' (soft) or 'h' (hard) - got '{}'", sorh),
                    0, 0, "wthresh", "", "numkit:wthresh:sorh");
    }
    if (t.isComplex()) {
        throw Error("wthresh: input 3 (T) must be real.", 0, 0, "wthresh", "", "numkit:wthresh:mustBeReal");
    }
    if (t.numel() != 1u &&
        (t.dims().rows() != x.dims().rows() || t.dims().cols() != x.dims().cols())) {
        throw Error(keel::format("wthresh: input 3 (T) must be a scalar or the same size as X."),
                    0, 0, "wthresh", "", "numkit:wthresh:size");
    }

    const bool wantSingle = (x.type() == ValueType::SINGLE || x.type() == ValueType::COMPLEX_SINGLE ||
                             t.type() == ValueType::SINGLE);
    const bool cplx = x.isComplex();
    const Dims dims = x.dims();
    if (x.numel() == 0u) {
        const ValueType vt = cplx
            ? (wantSingle ? ValueType::COMPLEX_SINGLE : ValueType::COMPLEX)
            : (wantSingle ? ValueType::SINGLE : ValueType::DOUBLE);
        return Value::matrix(dims.rows(), dims.cols(), vt, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = coerce::viewDouble(t, scratch);
    if (cplx) {
        keel::Array<keel::c64> out(x.numel(), scratch.allocator());
        keel::discard(stem::wavelet::threshold_complex(coerce::viewComplex(x, scratch), tv, hard, out.as_mut_ref()));
        return numkit::coerce::narrowDoubleToSingleIf(
            fromBuffer(dims, out.as_ref(), ValueType::COMPLEX, mr), wantSingle, mr);
    }
    keel::Array<keel::f64> out(x.numel(), scratch.allocator());
    keel::discard(stem::wavelet::threshold_real(coerce::viewDouble(x, scratch), tv, hard, out.as_mut_ref()));
    return fromBuffer(dims, out.as_ref(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
}

Value wentropy(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    if (!opts.empty() && opts.size() <= 2u && opts[0].isText()) {
        const keel::StringRef t0 = opts[0].asStringRef();
        const bool isLegacyKey = t0.is_one_of_ignore_ascii_case(
            {"shannon", "log energy", "logenergy", "threshold", "sure", "norm"});
        if (isLegacyKey || opts.size() == 1u) {
            const keel::f64 param = (opts.size() == 2u) ? opts[1].toScalar() : 0.0;
            const stem::wavelet::EntropyKind kind = parseEntropyKind(opts[0].toString(), param);
            keel::ArenaTemp scratch = keel::get_scratch(mr);
            return Value::scalar(stem::wavelet::entropy(coerce::viewDouble(x, scratch), kind, param), mr);
        }
    }

    stem::wavelet::ModwtEntropyKind kind = stem::wavelet::ModwtEntropyKind::Shannon;
    keel::f64 exponent = 2.0;
    keel::i32 level = 0;
    keel::String wname("sym4");
    bool scaled = true;
    bool reflection = false;

    if (!opts.empty()) {
        argcheck::ArgParser parser(opts, "wentropy", 2u);
        parser.forEachRawNvPair([&](keel::StringRef keyRaw, const Value &val) {
            if (keyRaw.equals_ignore_ascii_case("Entropy")) {
                const keel::StringRef e = val.asStringRef();
                if (e.equals_ignore_ascii_case("shannon"))      kind = stem::wavelet::ModwtEntropyKind::Shannon;
                else if (e.equals_ignore_ascii_case("renyi"))   kind = stem::wavelet::ModwtEntropyKind::Renyi;
                else if (e.equals_ignore_ascii_case("tsallis")) kind = stem::wavelet::ModwtEntropyKind::Tsallis;
                else {
                    throw Error(keel::format("wentropy: invalid Entropy '{}'", e),
                                0, 0, "wentropy", "", "numkit:wentropy:entropy");
                }
            } else if (keyRaw.equals_ignore_ascii_case("Exponent")) {
                exponent = argcheck::expectedReal(val, 2, "Exponent", "wentropy");
            } else if (keyRaw.equals_ignore_ascii_case("Level")) {
                level = argcheck::expectedPositiveInteger(
                    argcheck::expectedReal(val, 2, "Level", "wentropy"), 2, "Level", "wentropy");
            } else if (keyRaw.equals_ignore_ascii_case("Wavelet")) {
                wname = internal::argString(val);
            } else if (keyRaw.equals_ignore_ascii_case("Scaled")) {
                scaled = val.toBool();
            } else if (keyRaw.equals_ignore_ascii_case("Boundary")) {
                const keel::StringRef b = val.asStringRef();
                if (b.equals_ignore_ascii_case("reflection"))    reflection = true;
                else if (b.equals_ignore_ascii_case("periodic")) reflection = false;
                else throw Error("wentropy: invalid Boundary", 0, 0, "wentropy", "", "numkit:wentropy:boundary");
            } else {
                throw Error(keel::format("wentropy: unknown option '{}'", keyRaw),
                            0, 0, "wentropy", "", "numkit:wentropy:unknownOpt");
            }
        });
    }

    const auto fb = internal::lookupFilterBank(wname, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto res = stem::wavelet::modwt_entropy(coerce::viewDouble(x, scratch), level, fb, kind,
                                            exponent, scaled, reflection, mr);
    if (!res.is_ok()) {
        throw Error("wentropy: invalid input or parameter for MODWT entropy",
                    0, 0, "wentropy", "", "numkit:wentropy:invalidInput");
    }
    return fromBuffer(Dims(res->size(), 1u), res->as_ref(), ValueType::DOUBLE, mr);
}

void ddencmp(const Value &optVal,
             const Value &typeVal,
             const Value &x,
             keel::MutArrayRef<Value> outs,
             keel::Allocator *mr)
{
    const keel::String o = internal::lowerCopy(internal::argString(optVal));
    const keel::String t = internal::lowerCopy(internal::argString(typeVal));
    if (t != "wv" && t != "wp") {
        throw Error("ddencmp: type must be 'wv' (wavelet) or 'wp' (wavelet packet)",
                    0, 0, "ddencmp", "", "numkit:ddencmp:type");
    }
    if (o != "den" && o != "cmp") {
        throw Error("ddencmp: option must be 'den' (denoise) or 'cmp' (compress)",
                    0, 0, "ddencmp", "", "numkit:ddencmp:opt");
    }
    if (t == "wv" && outs.size() > 3u) {
        argcheck::checkNargout(outs.size(), 3u, "ddencmp");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::f64 med = 0.0;
    const bool is2D = (x.dims().rows() > 1u && x.dims().cols() > 1u);
    if (is2D) {
        const auto fb = internal::lookupFilterBank("db1", mr);
        auto mRes = stem::wavelet::ddencmp_2d_med_abs(coerce::viewMatDouble(x, scratch), fb, scratch.allocator());
        med = mRes.is_ok() ? *mRes : 0.0;
    } else {
        auto [cA, cD] = dwt<2u>(x, Value::fromString("db1", mr), {}, mr);
        keel::unused(cA);
        auto mRes = stem::wavelet::median_abs(coerce::viewDouble(cD, scratch), scratch.allocator());
        med = mRes.is_ok() ? *mRes : 0.0;
    }

    const bool isDen = (o == "den");
    if (t == "wp") {
        const keel::f64 thr = isDen ? stem::wavelet::ddencmp_wp_threshold(x.numel(), med) : med;
        const Value res[4] = {
            Value::scalar(thr, mr),
            Value::fromString("h", mr),
            Value::scalar(1.0, mr),
            Value::fromString(isDen ? "sure" : "shannon", mr),
        };
        fillOutputs(outs, 4u, [&](keel::usize idx) { return res[idx]; });
        return;
    }

    const keel::f64 thr = stem::wavelet::ddencmp_threshold(isDen, x.numel(), med);
    const Value res[3] = {
        Value::scalar(thr, mr),
        Value::fromString(isDen ? "s" : "h", mr),
        Value::scalar(1.0, mr),
    };
    fillOutputs(outs, 3u, [&](keel::usize idx) { return res[idx]; });
}

Value wnoisest(const Value &c, const Value &l, const Value &s, keel::Allocator *mr)
{
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (l.isUnset()) {
        if (c.isCell()) {
            Value out = Value::matrix(1u, c.numel(), ValueType::DOUBLE, mr);
            keel::f64 *dst = out.dataMut<keel::f64>();
            cells::forEach(c, [&](keel::usize idx, const Value &elem) {
                auto sig = stem::wavelet::noise_sigma_mad(coerce::viewDouble(elem, scratch), scratch.allocator());
                dst[idx] = sig.is_ok() ? *sig : 0.0;
            });
            return out;
        }
        auto res = stem::wavelet::wnoisest_rows(coerce::viewMatDouble(c, scratch), mr);
        if (!res.is_ok()) {
            throw Error("wnoisest: failed to estimate noise", 0, 0, "wnoisest", "", "numkit:wnoisest:failed");
        }
        return internal::rowFromReal(res->as_ref(), ValueType::DOUBLE, mr);
    }

    if (l.numel() < 3u) {
        throw Error("detcoef: L too short", 0, 0, "detcoef", "", "numkit:detcoef:size");
    }
    const auto lv = internal::readBookkeeping1D(l, "detcoef", "numkit:detcoef:bounds", mr);
    auto res = s.isUnset()
        ? stem::wavelet::wnoisest_levels(coerce::viewDouble(c, scratch), lv.as_ref(), mr)
        : stem::wavelet::wnoisest_levels(coerce::viewDouble(c, scratch), lv.as_ref(), coerce::viewDouble(s, scratch), mr);
    if (!res.is_ok()) {
        throw Error("wnoisest: level out of range [1, N]", 0, 0, "detcoef", "", "numkit:detcoef:level");
    }
    return internal::rowFromReal(res->as_ref(), ValueType::DOUBLE, mr);
}

Value wdenoise(const Value &x, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    stem::wavelet::DenoiseOptions dOpts;
    keel::String wname("sym4");
    keel::usize nvStart = 0u;

    if (!opts.empty() && !opts[0].isText()) {
        if (!opts[0].isEmpty()) {
            dOpts.level = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(opts[0], 2, "level", "wdenoise"), 2, "level", "wdenoise");
        }
        nvStart = 1u;
        if (opts.size() == 2u && opts[1].isText() && !opts[1].isEmpty()) {
            wname = opts[1].toString();
            nvStart = 2u;
        }
    }

    if (nvStart < opts.size()) {
        argcheck::ArgParser parser(opts.slice(nvStart), "wdenoise", 2u + nvStart);
        parser.forEachRawNvPair([&](keel::StringRef keyRaw, const Value &val) {
            if (keyRaw.equals_ignore_ascii_case("Wavelet")) {
                wname = internal::argString(val);
            } else if (keyRaw.equals_ignore_ascii_case("DenoisingMethod")) {
                const keel::StringRef m = val.asStringRef();
                if (m.equals_ignore_ascii_case("Bayes"))                     dOpts.method = stem::wavelet::DenoiseMethod::Bayes;
                else if (m.equals_ignore_ascii_case("UniversalThreshold"))   dOpts.method = stem::wavelet::DenoiseMethod::UniversalThreshold;
                else if (m.equals_ignore_ascii_case("SURE"))                 dOpts.method = stem::wavelet::DenoiseMethod::Sure;
                else if (m.equals_ignore_ascii_case("Minimax"))              dOpts.method = stem::wavelet::DenoiseMethod::Minimax;
                else if (m.equals_ignore_ascii_case("BlockJS"))              dOpts.method = stem::wavelet::DenoiseMethod::BlockJS;
                else if (m.equals_ignore_ascii_case("FDR"))                  dOpts.method = stem::wavelet::DenoiseMethod::FDR;
                else throw Error(keel::format("wdenoise: invalid DenoisingMethod '{}'", m), 0, 0, "wdenoise", "", "numkit:wdenoise:method");
            } else if (keyRaw.equals_ignore_ascii_case("ThresholdRule")) {
                const keel::StringRef r = val.asStringRef();
                if (r.equals_ignore_ascii_case("Median"))      dOpts.rule = stem::wavelet::ThresholdRule::Median;
                else if (r.equals_ignore_ascii_case("Mean"))   dOpts.rule = stem::wavelet::ThresholdRule::Mean;
                else if (r.equals_ignore_ascii_case("Soft"))   dOpts.rule = stem::wavelet::ThresholdRule::Soft;
                else if (r.equals_ignore_ascii_case("Hard"))   dOpts.rule = stem::wavelet::ThresholdRule::Hard;
                else throw Error(keel::format("wdenoise: invalid ThresholdRule '{}'", r), 0, 0, "wdenoise", "", "numkit:wdenoise:rule");
            } else if (keyRaw.equals_ignore_ascii_case("NoiseEstimate")) {
                const keel::StringRef n = val.asStringRef();
                if (n.equals_ignore_ascii_case("LevelIndependent"))     dOpts.noise = stem::wavelet::NoiseEstimate::LevelIndependent;
                else if (n.equals_ignore_ascii_case("LevelDependent"))  dOpts.noise = stem::wavelet::NoiseEstimate::LevelDependent;
                else throw Error(keel::format("wdenoise: invalid NoiseEstimate '{}'", n), 0, 0, "wdenoise", "", "numkit:wdenoise:noise");
            } else {
                throw Error(keel::format("wdenoise: unknown option '{}'", keyRaw), 0, 0, "wdenoise", "", "numkit:wdenoise:unknownOpt");
            }
        });
    }

    const auto fb = internal::lookupFilterBank(wname, mr);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.dims().rows() > 1u && x.dims().cols() > 1u) {
        auto res = stem::wavelet::denoise_wavelet_cols(coerce::viewMatDouble(x, scratch), fb, dOpts, mr);
        if (!res.is_ok()) throw Error("wdenoise: failed to denoise matrix", 0, 0, "wdenoise", "", "numkit:wdenoise:failed");
        return internal::matFromReal(res->data.as_ref(), res->rows, res->cols, ValueType::DOUBLE, mr);
    }
    if (x.numel() < 2u) {
        return fromBuffer(x.dims(), coerce::viewDouble(x, scratch), ValueType::DOUBLE, mr);
    }
    auto res = stem::wavelet::denoise_wavelet(coerce::viewDouble(x, scratch), fb, dOpts, mr);
    if (!res.is_ok()) throw Error("wdenoise: failed to denoise signal", 0, 0, "wdenoise", "", "numkit:wdenoise:failed");
    return fromBuffer(x.dims(), res->as_ref(), ValueType::DOUBLE, mr);
}

Value wpdec(const Value &x,
            const Value &nVal,
            const Value &wnameVal,
            const Value &entVal,
            const Value &pVal,
            keel::Allocator *mr)
{
    const keel::i32 n = argcheck::expectedPositiveInteger(
        argcheck::expectedReal(nVal, 2, "N", "wpdec"), 2, "N", "wpdec");
    const keel::String wname = internal::argString(wnameVal);
    const keel::String entName = entVal.isUnset() ? keel::String("shannon") : internal::argString(entVal);
    const keel::f64 entPar = (!pVal.isUnset() && !pVal.isEmpty())
        ? argcheck::expectedReal(pVal, 5, "P", "wpdec")
        : 0.0;
    const auto entKind = parseEntropyKind(entName, entPar);
    const auto fb = internal::lookupFilterBank(wname, mr);
    const bool isCol = (x.dims().rows() > 1u && x.dims().cols() == 1u);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto wtRes = stem::wavelet::wpdec_tree(coerce::viewDouble(x, scratch), n, fb, entKind, entPar, scratch.allocator());
    if (!wtRes.is_ok()) {
        throw Error("wpdec: failed to build wavelet packet tree", 0, 0, "wpdec", "", "numkit:wpdec:failed");
    }
    return wpTreeToValue(*wtRes, wname, entName, entPar, isCol, mr);
}

Value wpcoef(const Value &tree, const Value &nodeVal, keel::Allocator *mr)
{
    checkWpTree(tree, "wpcoef");
    const Value node = nodeVal.isUnset() ? Value::scalar(0.0, mr) : nodeVal;
    const keel::usize idx = parseWpNode(node, "wpcoef");
    const Value &nodes = structs::field(tree, "nodes");
    if (idx >= nodes.numel() || cells::at(nodes, idx).isEmpty()) {
        throw Error(keel::format("wpcoef: node {} does not exist in tree", idx),
                    0, 0, "wpcoef", "", "numkit:wpcoef:nonexistentNode");
    }
    return cells::at(nodes, idx);
}

Value wprec(const Value &tree, keel::Allocator *mr)
{
    checkWpTree(tree, "wprec");
    const keel::String wname = structs::field(tree, "wname").toString();
    const bool isCol = structs::hasField(tree, "isColumn") && structs::field(tree, "isColumn").toBool();
    const auto fb = internal::lookupFilterBank(wname, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const stem::wavelet::WpTree wt = valueToWpTree(tree, scratch.allocator());
    auto recRes = stem::wavelet::wprec_tree(wt, fb, mr);
    if (!recRes.is_ok()) {
        throw Error("wprec: failed to reconstruct signal", 0, 0, "wprec", "", "numkit:wprec:invalidTree");
    }
    const Dims outDims = isCol ? Dims(recRes->size(), 1u) : Dims(1u, recRes->size());
    return fromBuffer(outDims, recRes->as_ref(), ValueType::DOUBLE, mr);
}

void wpsplt(const Value &tree,
            const Value &node,
            keel::MutArrayRef<Value> outs,
            keel::Allocator *mr)
{
    checkWpTree(tree, "wpsplt");
    const keel::usize idx = parseWpNode(node, "wpsplt");
    const Value &oldNodes = structs::field(tree, "nodes");
    const Value &oldLeaf = structs::field(tree, "isLeaf");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (idx >= oldNodes.numel() || cells::at(oldNodes, idx).isEmpty()) {
        throw Error(keel::format("wpsplt: node {} does not exist in tree", idx),
                    0, 0, "wpsplt", "", "numkit:wpsplt:nonexistentNode");
    }
    if (coerce::viewDouble(oldLeaf, scratch)[idx] == 0.0) {
        throw Error(keel::format("wpsplt: node {} is not a terminal leaf node", idx),
                    0, 0, "wpsplt", "", "numkit:wpsplt:notTerminalNode");
    }

    const keel::String wname = structs::field(tree, "wname").toString();
    const keel::String entName = structs::hasField(tree, "entName") ? structs::field(tree, "entName").toString()
                                                          : keel::String("shannon");
    const keel::f64 entPar = structs::hasField(tree, "entPar") ? structs::field(tree, "entPar").toScalar() : 0.0;
    const bool isCol = structs::hasField(tree, "isColumn") && structs::field(tree, "isColumn").toBool();
    const auto entKind = parseEntropyKind(entName, entPar);
    const auto fb = internal::lookupFilterBank(wname, mr);
    const stem::wavelet::WpTree wt = valueToWpTree(tree, scratch.allocator());

    auto res = stem::wavelet::wpsplt_tree(wt, idx, fb, entKind, entPar, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("wpsplt: failed to split node", 0, 0, "wpsplt", "", "numkit:wpsplt:failed");
    }
    Value outTree = wpTreeToValue(res->tree, wname, entName, entPar, isCol, mr);
    const Dims caDims = isCol ? Dims(res->ca.size(), 1u) : Dims(1u, res->ca.size());
    const Dims cdDims = isCol ? Dims(res->cd.size(), 1u) : Dims(1u, res->cd.size());
    Value outCa = fromBuffer(caDims, res->ca.as_ref(), ValueType::DOUBLE, mr);
    Value outCd = fromBuffer(cdDims, res->cd.as_ref(), ValueType::DOUBLE, mr);
    fillOutputs(outs, 3u, [&](keel::usize k) {
        return (k == 0u) ? outTree : ((k == 1u) ? outCa : outCd);
    });
}

void besttree(const Value &tree, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    checkWpTree(tree, "besttree");
    const keel::String wname = structs::field(tree, "wname").toString();
    const keel::String entName = structs::hasField(tree, "entName") ? structs::field(tree, "entName").toString()
                                                          : keel::String("shannon");
    const keel::f64 entPar = structs::hasField(tree, "entPar") ? structs::field(tree, "entPar").toScalar() : 0.0;
    const bool isCol = structs::hasField(tree, "isColumn") && structs::field(tree, "isColumn").toBool();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const stem::wavelet::WpTree wt = valueToWpTree(tree, scratch.allocator());
    auto res = stem::wavelet::besttree_prune(wt, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("besttree: failed to prune wavelet packet tree", 0, 0, "besttree", "", "numkit:besttree:invalidTree");
    }
    Value outTree = wpTreeToValue(res->tree, wname, entName, entPar, isCol, mr);
    Value entCol = fromBuffer(Dims(res->active_entropy.size(), 1u),
                                     res->active_entropy.as_ref(), ValueType::DOUBLE, mr);
    fillOutputs(outs, 2u, [&](keel::usize k) { return (k == 0u) ? outTree : entCol; });
}

} // namespace numkit::wavelet
