// Denoising, thresholding, noise estimation, entropy, and wavelet packet trees.

#include "wavelet_internal.hpp"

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

void checkWpTree(const Value &tree, const char *fn)
{
    if (!tree.isStruct() || !tree.hasField("nodes") || !tree.hasField("isLeaf") ||
        !tree.hasField("wname") || !tree.hasField("depth")) {
        throw Error(keel::format("{}: T must be a wavelet packet tree struct from wpdec", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidTree", fn));
    }
}

keel::usize parseWpNode(const Value &node, const char *fn)
{
    if (!node.isNumeric() || node.isComplex() || node.isEmpty()) {
        throw Error(keel::format("{}: NODE must be a non-negative integer or [depth, pos] pair", fn),
                    0, 0, fn, "", keel::format("numkit:{}:invalidNode", fn));
    }
    keel::ArenaTemp scratch = keel::get_scratch();
    const auto nv = node.viewDouble(scratch);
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
    Value nodes = Value::cellFromGrid(1u, totalNodes, mr, [&](keel::usize, keel::usize k) {
        if (wt.has_node[k] == 0u) return Value();
        const Dims dims = isCol ? Dims(wt.nodes[k].size(), 1u) : Dims(1u, wt.nodes[k].size());
        return Value::fromBuffer(dims, wt.nodes[k].as_ref(), ValueType::DOUBLE, mr);
    });
    Value isLeaf = Value::fromBuffer(Dims(1u, totalNodes), wt.is_leaf.as_ref(), ValueType::DOUBLE, mr);
    Value entropy = Value::fromBuffer(Dims(1u, totalNodes), wt.entropy.as_ref(), ValueType::DOUBLE, mr);

    Value t = Value::structure(mr);
    t.setFieldAll("order", Value::scalar(2.0, mr));
    t.setFieldAll("depth", Value::scalar(keel::as<keel::f64>(wt.depth), mr));
    t.setFieldAll("wname", Value::fromString(wname, mr));
    t.setFieldAll("entName", Value::fromString(entName, mr));
    t.setFieldAll("entPar", Value::scalar(entPar, mr));
    t.setFieldAll("isColumn", Value::logicalScalar(isCol, mr));
    t.setFieldAll("nodes", keel::move(nodes));
    t.setFieldAll("isLeaf", keel::move(isLeaf));
    t.setFieldAll("entropy", keel::move(entropy));
    return t;
}

stem::wavelet::WpTree valueToWpTree(const Value &treeVal, keel::Allocator *alloc)
{
    const Value &nodesVal = treeVal.field("nodes");
    const Value &leafVal = treeVal.field("isLeaf");
    const Value &entVal = treeVal.field("entropy");
    const keel::usize nNodes = nodesVal.numel();

    stem::wavelet::WpTree wt(alloc);
    wt.depth = keel::as<keel::i32>(treeVal.field("depth").toScalar());
    wt.nodes.resize(nNodes);
    wt.has_node.assign(nNodes, keel::as<keel::u8>(0u));
    wt.is_leaf = leafVal.toDoubleArray(alloc);
    wt.entropy = entVal.toDoubleArray(alloc);

    nodesVal.forEachCell([&](keel::usize idx, const Value &elem) {
        if (!elem.isEmpty()) {
            wt.nodes[idx] = elem.toDoubleArray(alloc);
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
    if (t.type() == ValueType::COMPLEX) {
        throw Error("wthresh: input 3 (T) must be real.", 0, 0, "wthresh", "", "numkit:wthresh:mustBeReal");
    }
    if (t.numel() != 1u &&
        (t.dims().rows() != x.dims().rows() || t.dims().cols() != x.dims().cols())) {
        throw Error(keel::format("wthresh: input 3 (T) must be a scalar or the same size as X."),
                    0, 0, "wthresh", "", "numkit:wthresh:size");
    }

    const bool wantSingle = (x.type() == ValueType::SINGLE || x.isSingleComplex() ||
                             t.type() == ValueType::SINGLE || t.isSingleComplex());
    const bool cplx = (x.type() == ValueType::COMPLEX);
    const Dims dims = x.dims();
    if (x.numel() == 0u) {
        Value y = cplx ? Value::complexMatrix(dims.rows(), dims.cols(), mr)
                       : Value::matrix(dims.rows(), dims.cols(),
                                       wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
        if (cplx && wantSingle) y.setSingleComplex(true);
        return y;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto tv = t.viewDouble(scratch);
    if (cplx) {
        keel::Array<keel::c64> out(x.numel(), scratch.allocator());
        (void)stem::wavelet::threshold_complex(x.viewComplex(scratch), tv, hard, out.as_mut_ref());
        Value y = Value::fromBuffer(dims, out.as_ref(), ValueType::COMPLEX, mr);
        if (wantSingle) y.setSingleComplex(true);
        return y;
    }
    keel::Array<keel::f64> out(x.numel(), scratch.allocator());
    (void)stem::wavelet::threshold_real(x.viewDouble(scratch), tv, hard, out.as_mut_ref());
    return Value::fromBuffer(dims, out.as_ref(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
}

Value wentropy(const Value &x, const Value &typeVal, const Value &pVal, keel::Allocator *mr)
{
    const keel::String type = internal::argString(typeVal);
    const keel::f64 param = pVal.isUnset() ? 0.0 : pVal.toScalar();
    const stem::wavelet::EntropyKind kind = parseEntropyKind(type, param);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    return Value::scalar(stem::wavelet::entropy(x.viewDouble(scratch), kind, param), mr);
}

void ddencmp(const Value &optVal,
             const Value &typeVal,
             const Value &x,
             keel::MutArrayRef<Value> outs,
             keel::Allocator *mr)
{
    const keel::String o = internal::lowerCopy(internal::argString(optVal));
    const keel::String t = internal::lowerCopy(internal::argString(typeVal));
    if (t == "wp") {
        throw Error("ddencmp: wavelet-packet ('wp') defaults are not yet supported (use 'wv')",
                    0, 0, "ddencmp", "", "numkit:ddencmp:wp");
    }
    if (t != "wv") {
        throw Error("ddencmp: type must be 'wv' (wavelet) or 'wp'",
                    0, 0, "ddencmp", "", "numkit:ddencmp:type");
    }
    if (o != "den" && o != "cmp") {
        throw Error("ddencmp: option must be 'den' (denoise) or 'cmp' (compress)",
                    0, 0, "ddencmp", "", "numkit:ddencmp:opt");
    }

    auto [cA, cD] = dwt<2u>(x, Value::fromString("db1", mr), {}, mr);
    (void)cA;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto medRes = stem::wavelet::median_abs(cD.viewDouble(scratch), scratch.allocator());
    const keel::f64 med = medRes.is_ok() ? *medRes : 0.0;
    const keel::f64 sigma = med / 0.6745;
    const keel::f64 n = keel::as<keel::f64>(x.numel());

    const Value res[3] = {
        Value::scalar((o == "den") ? (keel::sqrt(2.0 * keel::log(n)) * sigma) : med, mr),
        Value::fromString((o == "den") ? "s" : "h", mr),
        Value::scalar(1.0, mr),
    };
    Value::fillOutputs(outs, 3u, [&](keel::usize idx) { return res[idx]; });
}

Value wnoisest(const Value &c, const Value &l, const Value &s, keel::Allocator *mr)
{
    if (l.numel() < 3u) {
        throw Error("detcoef: L too short", 0, 0, "detcoef", "", "numkit:detcoef:size");
    }
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto lv = internal::readBookkeeping1D(l, "detcoef", "numkit:detcoef:bounds", mr);
    auto res = stem::wavelet::wnoisest_levels(c.viewDouble(scratch), lv.as_ref(),
                                              s.viewDouble(scratch), mr);
    if (!res.is_ok()) {
        throw Error("wnoisest: level out of range [1, N]", 0, 0, "detcoef", "", "numkit:detcoef:level");
    }
    return internal::rowFromReal(res->as_ref(), ValueType::DOUBLE, mr);
}

Value wdenoise(const Value &x, const Value &levelVal, const Value &wnameVal, keel::Allocator *mr)
{
    const keel::i32 level = (!levelVal.isUnset() && !levelVal.isEmpty())
        ? argcheck::expectedPositiveInteger(argcheck::expectedReal(levelVal, 2, "level", "wdenoise"),
                                            2, "level", "wdenoise")
        : -1;
    const keel::String w = (!wnameVal.isUnset() && !wnameVal.isEmpty())
        ? internal::argString(wnameVal)
        : keel::String("sym4");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (x.numel() < 2u) {
        return Value::fromBuffer(x.dims(), x.viewDouble(scratch), ValueType::DOUBLE, mr);
    }
    const auto fb = internal::lookupFilterBank(w, mr);
    auto recRes = stem::wavelet::denoise_visushrink(x.viewDouble(scratch), level, fb, mr);
    if (!recRes.is_ok()) {
        throw Error("wdenoise: failed to denoise signal", 0, 0, "wdenoise", "", "numkit:wdenoise:failed");
    }
    return internal::rowFromReal(recRes->as_ref(), ValueType::DOUBLE, mr);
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
    auto wtRes = stem::wavelet::wpdec_tree(x.viewDouble(scratch), n, fb, entKind, entPar, scratch.allocator());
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
    const Value &nodes = tree.field("nodes");
    if (idx >= nodes.numel() || nodes.cellAt(idx).isEmpty()) {
        throw Error(keel::format("wpcoef: node {} does not exist in tree", idx),
                    0, 0, "wpcoef", "", "numkit:wpcoef:nonexistentNode");
    }
    return nodes.cellAt(idx);
}

Value wprec(const Value &tree, keel::Allocator *mr)
{
    checkWpTree(tree, "wprec");
    const keel::String wname = tree.field("wname").toString();
    const bool isCol = tree.hasField("isColumn") && tree.field("isColumn").toBool();
    const auto fb = internal::lookupFilterBank(wname, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const stem::wavelet::WpTree wt = valueToWpTree(tree, scratch.allocator());
    auto recRes = stem::wavelet::wprec_tree(wt, fb, mr);
    if (!recRes.is_ok()) {
        throw Error("wprec: failed to reconstruct signal", 0, 0, "wprec", "", "numkit:wprec:invalidTree");
    }
    const Dims outDims = isCol ? Dims(recRes->size(), 1u) : Dims(1u, recRes->size());
    return Value::fromBuffer(outDims, recRes->as_ref(), ValueType::DOUBLE, mr);
}

void wpsplt(const Value &tree,
            const Value &node,
            keel::MutArrayRef<Value> outs,
            keel::Allocator *mr)
{
    checkWpTree(tree, "wpsplt");
    const keel::usize idx = parseWpNode(node, "wpsplt");
    const Value &oldNodes = tree.field("nodes");
    const Value &oldLeaf = tree.field("isLeaf");
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    if (idx >= oldNodes.numel() || oldNodes.cellAt(idx).isEmpty()) {
        throw Error(keel::format("wpsplt: node {} does not exist in tree", idx),
                    0, 0, "wpsplt", "", "numkit:wpsplt:nonexistentNode");
    }
    if (oldLeaf.viewDouble(scratch)[idx] == 0.0) {
        throw Error(keel::format("wpsplt: node {} is not a terminal leaf node", idx),
                    0, 0, "wpsplt", "", "numkit:wpsplt:notTerminalNode");
    }

    const keel::String wname = tree.field("wname").toString();
    const keel::String entName = tree.hasField("entName") ? tree.field("entName").toString()
                                                          : keel::String("shannon");
    const keel::f64 entPar = tree.hasField("entPar") ? tree.field("entPar").toScalar() : 0.0;
    const bool isCol = tree.hasField("isColumn") && tree.field("isColumn").toBool();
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
    Value outCa = Value::fromBuffer(caDims, res->ca.as_ref(), ValueType::DOUBLE, mr);
    Value outCd = Value::fromBuffer(cdDims, res->cd.as_ref(), ValueType::DOUBLE, mr);
    Value::fillOutputs(outs, 3u, [&](keel::usize k) {
        return (k == 0u) ? outTree : ((k == 1u) ? outCa : outCd);
    });
}

void besttree(const Value &tree, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    checkWpTree(tree, "besttree");
    const keel::String wname = tree.field("wname").toString();
    const keel::String entName = tree.hasField("entName") ? tree.field("entName").toString()
                                                          : keel::String("shannon");
    const keel::f64 entPar = tree.hasField("entPar") ? tree.field("entPar").toScalar() : 0.0;
    const bool isCol = tree.hasField("isColumn") && tree.field("isColumn").toBool();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const stem::wavelet::WpTree wt = valueToWpTree(tree, scratch.allocator());
    auto res = stem::wavelet::besttree_prune(wt, scratch.allocator());
    if (!res.is_ok()) {
        throw Error("besttree: failed to prune wavelet packet tree", 0, 0, "besttree", "", "numkit:besttree:invalidTree");
    }
    Value outTree = wpTreeToValue(res->tree, wname, entName, entPar, isCol, mr);
    Value entCol = Value::fromBuffer(Dims(res->active_entropy.size(), 1u),
                                     res->active_entropy.as_ref(), ValueType::DOUBLE, mr);
    Value::fillOutputs(outs, 2u, [&](keel::usize k) { return (k == 0u) ? outTree : entCol; });
}

} // namespace numkit::wavelet
