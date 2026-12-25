#pragma once

#include "core.hpp"
#include "discovery.hpp"
#include "learning.hpp"

#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace x12 {

struct LearnReport {
    int64_t concept_id = -1;
    std::string event = "query";
    int64_t head_idx = -1;
    std::string transfer_mode = "none";
    double shared_audit = 0.0;
    double agreement = 0.0;
    double draft_audit = 0.0;
    double corrected_audit = 0.0;
    bool accepted = false;
    AutoNoisyStats auto_stats;
};

struct ReviseReport {
    bool revised = false;
    int64_t concept_id = -1;
    int64_t new_version = 1;
    double old_acc_on_new_rule = 0.0;
    double new_acc_on_new_rule = 0.0;
};

struct SleepReport {
    size_t trunk_width_before = 0;
    size_t trunk_width_after = 0;
    double sfpe_max_drift = 0.0;
    size_t anchor_exact_matches = 0;
    size_t anchor_total = 0;
    double anchor_retention_rate = 1.0;
};

struct Xavier12Cpp {
    size_t dim = 16;
    AutonomousConceptDiscoverer discoverer;
    UnifiedContinualTrunkD trunk;
    FastDeltaKVBankD fast_kv;

    std::vector<SkillEnsemble> heads;
    std::vector<std::string> head_task_types;
    std::map<int64_t, int64_t> links;
    std::map<int64_t, AffineAdapter> adapters;
    std::map<int64_t, std::pair<MatF, std::vector<int64_t>>> anchors;

    explicit Xavier12Cpp(size_t d = 16, size_t trunk_h = 64)
        : dim(d), discoverer(d), trunk(d, trunk_h), fast_kv(d, d) {}

    std::vector<int64_t> discover(const MatF& x, size_t min_cluster = 32) {
        return discoverer.discover(x, min_cluster);
    }

    int64_t discover_nested(int64_t parent_id, const MatF& x, const std::vector<uint8_t>* mask = nullptr, size_t min_pts = 24) {
        return discoverer.discover_nested(parent_id, x, mask, min_pts);
    }

    std::vector<int64_t> route(const MatF& x) const {
        return discoverer.route(x);
    }

    std::pair<MatF, std::vector<size_t>> subset_centered(const MatF& x, int64_t cid) const {
        auto r = discoverer.route(x);
        std::vector<size_t> idx;
        for (size_t i = 0; i < x.rows; ++i) if (r[i] == cid) idx.push_back(i);
        MatF out = x.select_rows(idx);
        const auto& ctr = discoverer.manifolds[static_cast<size_t>(cid)].center;
        for (size_t i = 0; i < out.rows; ++i) {
            float* row = out.row(i);
            for (size_t j = 0; j < dim; ++j) row[j] -= static_cast<float>(ctr[j]);
        }
        return {std::move(out), std::move(idx)};
    }

    LearnReport learn_concept(
        int64_t cid,
        const MatF& xn_raw,
        const std::vector<int64_t>* yn_cls,
        const MatF* yn_reg,
        const MatF* xv_raw,
        const std::vector<int64_t>* yv_cls,
        const MatF* yv_reg,
        const MatF* xa_raw,
        const std::vector<int64_t>* ya_cls,
        const MatF* ya_reg,
        const std::string& task_type = "binary",
        size_t out_dim = 2,
        uint64_t seed = 12301ULL,
        bool allow_sharing = true
    ) {
        LearnReport rep;
        rep.concept_id = cid;
        auto [xn, in_idx] = subset_centered(xn_raw, cid);
        if (xn.rows < 24) return rep;

        std::vector<int64_t> ync, yvc, yac;
        MatF ynr, yvr, yar, xv, xa;
        if (task_type == "regression") {
            ynr = yn_reg->select_rows(in_idx);
        } else {
            ync.resize(in_idx.size());
            for (size_t i = 0; i < in_idx.size(); ++i) ync[i] = (*yn_cls)[in_idx[i]];
        }
        bool has_v = false, has_a = false;
        if (xv_raw) {
            auto [s, iv] = subset_centered(*xv_raw, cid);
            xv = std::move(s);
            if (task_type == "regression") yvr = yv_reg->select_rows(iv);
            else {
                yvc.resize(iv.size());
                for (size_t i = 0; i < iv.size(); ++i) yvc[i] = (*yv_cls)[iv[i]];
            }
            has_v = (xv.rows > 0);
        }
        if (xa_raw) {
            auto [s, ia] = subset_centered(*xa_raw, cid);
            xa = std::move(s);
            if (task_type == "regression") yar = ya_reg->select_rows(ia);
            else {
                yac.resize(ia.size());
                for (size_t i = 0; i < ia.size(); ++i) yac[i] = (*ya_cls)[ia[i]];
            }
            has_a = (xa.rows > 0);
        }

        auto lr = learn_verified_and_correct(
            xn,
            (task_type == "regression") ? nullptr : &ync,
            (task_type == "regression") ? &ynr : nullptr,
            has_v ? &xv : nullptr,
            (has_v && task_type != "regression") ? &yvc : nullptr,
            (has_v && task_type == "regression") ? &yvr : nullptr,
            has_a ? &xa : nullptr,
            (has_a && task_type != "regression") ? &yac : nullptr,
            (has_a && task_type == "regression") ? &yar : nullptr,
            task_type,
            out_dim,
            seed + static_cast<uint64_t>(cid) * 17ULL
        );
        double loc_aud = lr.accepted ? lr.corrected_audit : lr.draft_audit;

        TransferResult tr;
        if (allow_sharing && task_type == "binary" && has_v && has_a) {
            tr = find_transferable_skill(heads, head_task_types, xv, yvc, xa, yac, lr.selected, loc_aud, task_type);
        }
        if (tr.matched) {
            links[cid] = tr.head_idx;
            adapters[cid] = std::move(tr.adapter);
            rep.event = "shared";
        } else if (task_type == "binary" && has_a && loc_aud < 0.72) {
            rep.event = "defer";
        } else {
            int64_t j = static_cast<int64_t>(heads.size());
            heads.push_back(std::move(lr.selected));
            head_task_types.push_back(task_type);
            links[cid] = j;
            adapters[cid] = AffineAdapter(dim);
            rep.event = "learned";
        }
        auto& m = discoverer.manifolds[static_cast<size_t>(cid)];
        m.task_type = task_type;
        m.out_dim = out_dim;

        if (rep.event == "learned" || rep.event == "shared") {
            MatF ax = has_a ? xa.slice_rows(0, std::min<size_t>(64, xa.rows)) : xn.slice_rows(0, std::min<size_t>(64, xn.rows));
            for (size_t i = 0; i < ax.rows; ++i) for (size_t j = 0; j < dim; ++j) ax(i, j) += static_cast<float>(m.center[j]);
            anchors[cid] = {ax, predict(ax)};
        }

        rep.head_idx = links.count(cid) ? links[cid] : -1;
        rep.transfer_mode = tr.mode;
        rep.shared_audit = tr.shared_audit;
        rep.agreement = tr.agreement;
        rep.draft_audit = lr.draft_audit;
        rep.corrected_audit = lr.corrected_audit;
        rep.accepted = lr.accepted;
        rep.auto_stats = lr.auto_stats;
        return rep;
    }

    ReviseReport revise_concept(
        int64_t cid,
        const MatF& xv_raw,
        const std::vector<int64_t>& yv_cls,
        const MatF& xa_raw,
        const std::vector<int64_t>& ya_cls,
        uint64_t seed = 12901ULL
    ) {
        ReviseReport rep;
        rep.concept_id = cid;
        auto [xv, iv] = subset_centered(xv_raw, cid);
        auto [xa, ia] = subset_centered(xa_raw, cid);
        if (xv.rows < 16 || xa.rows < 16) return rep;
        std::vector<int64_t> yv(iv.size()), ya(ia.size());
        for (size_t i = 0; i < iv.size(); ++i) yv[i] = yv_cls[iv[i]];
        for (size_t i = 0; i < ia.size(); ++i) ya[i] = ya_cls[ia[i]];

        auto& m = discoverer.manifolds[static_cast<size_t>(cid)];
        MatF xa_abs = xa;
        for (size_t i = 0; i < xa_abs.rows; ++i) for (size_t j = 0; j < dim; ++j) xa_abs(i, j) += static_cast<float>(m.center[j]);
        double old_acc = accuracy_cls(predict(xa_abs), ya);

        uint64_t base = seed + static_cast<uint64_t>(cid) * 31ULL + static_cast<uint64_t>(m.version);
        ConceptSkillNet f1(dim, 96, 48, 2, 0.0f, true, base);
        ConceptSkillNet f2(dim, 96, 48, 2, 0.0f, true, base + 77ULL);
        fit_clean_net(f1, xv, &yv, nullptr, false, 90, 0.006f, 0.02f, 0.0f, base);
        fit_clean_net(f2, xv, &yv, nullptr, false, 90, 0.006f, 0.02f, 0.0f, base + 77ULL);
        SkillEnsemble fresh;
        fresh.members.push_back(std::move(f1));
        fresh.members.push_back(std::move(f2));
        double new_acc = eval_acc(fresh, xa, ya);
        if (new_acc <= old_acc) {
            rep.old_acc_on_new_rule = old_acc;
            rep.new_acc_on_new_rule = new_acc;
            return rep;
        }
        int64_t j = static_cast<int64_t>(heads.size());
        heads.push_back(std::move(fresh));
        head_task_types.push_back("binary");
        links[cid] = j;
        adapters[cid] = AffineAdapter(dim);
        m.version += 1;
        MatF ax = xa_abs.slice_rows(0, std::min<size_t>(64, xa_abs.rows));
        anchors[cid] = {ax, predict(ax)};
        rep.revised = true;
        rep.new_version = m.version;
        rep.old_acc_on_new_rule = old_acc;
        rep.new_acc_on_new_rule = new_acc;
        return rep;
    }

    std::vector<int64_t> predict(const MatF& x) const {
        auto r = discoverer.route(x);
        std::vector<int64_t> out(x.rows, -1);
        for (const auto& [cid, hidx] : links) {
            std::vector<size_t> idx;
            for (size_t i = 0; i < x.rows; ++i) if (r[i] == cid) idx.push_back(i);
            if (idx.empty()) continue;
            const auto& m = discoverer.manifolds[static_cast<size_t>(cid)];
            MatF loc = x.select_rows(idx);
            for (size_t i = 0; i < loc.rows; ++i) for (size_t j = 0; j < dim; ++j) loc(i, j) -= static_cast<float>(m.center[j]);
            MatF z = adapters.at(cid).apply(loc);
            if (m.task_type == "regression") {
                for (size_t i : idx) out[i] = 0;
            } else {
                auto p = heads[static_cast<size_t>(hidx)].predict_cls(z);
                for (size_t i = 0; i < idx.size(); ++i) out[idx[i]] = p[i];
            }
        }
        return out;
    }

    MatF predict_concept_logits(int64_t cid, const MatF& x) const {
        const auto& m = discoverer.manifolds[static_cast<size_t>(cid)];
        MatF loc = x;
        for (size_t i = 0; i < loc.rows; ++i) for (size_t j = 0; j < dim; ++j) loc(i, j) -= static_cast<float>(m.center[j]);
        MatF z = adapters.at(cid).apply(loc);
        return heads[static_cast<size_t>(links.at(cid))].forward(z);
    }

    SleepReport sleep_consolidate(size_t sfpe_grow = 16) {
        SleepReport sr;
        sr.trunk_width_before = trunk.hidden_dim;
        Rng prng(999ULL);
        MatD probe(32, dim);
        for (double& v : probe.data) v = prng.normal01();
        std::vector<MatD> before;
        for (size_t i = 0; i < trunk.readouts.size(); ++i) before.push_back(trunk.forward_skill(probe, i));
        sr.trunk_width_after = trunk.expand_sfpe(sfpe_grow);
        for (size_t i = 0; i < trunk.readouts.size(); ++i) {
            MatD after = trunk.forward_skill(probe, i);
            for (size_t k = 0; k < after.data.size(); ++k) {
                sr.sfpe_max_drift = std::max(sr.sfpe_max_drift, std::abs(after.data[k] - before[i].data[k]));
            }
        }
        for (const auto& [cid, pair] : anchors) {
            auto p = predict(pair.first);
            sr.anchor_total += pair.second.size();
            for (size_t i = 0; i < p.size(); ++i) if (p[i] == pair.second[i]) ++sr.anchor_exact_matches;
        }
        sr.anchor_retention_rate = (sr.anchor_total == 0) ? 1.0 : static_cast<double>(sr.anchor_exact_matches) / static_cast<double>(sr.anchor_total);
        return sr;
    }

    void save_bin(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) throw std::runtime_error("cannot write checkpoint: " + path);
        out.write("X12C", 4);
        uint32_t ver = 1, d = static_cast<uint32_t>(dim);
        out.write(reinterpret_cast<const char*>(&ver), 4);
        out.write(reinterpret_cast<const char*>(&d), 4);
        discoverer.serialize(out);
        fast_kv.serialize(out);
        uint32_t nh = static_cast<uint32_t>(heads.size());
        out.write(reinterpret_cast<const char*>(&nh), 4);
        for (size_t i = 0; i < heads.size(); ++i) {
            heads[i].serialize(out);
            uint32_t tl = static_cast<uint32_t>(head_task_types[i].size());
            out.write(reinterpret_cast<const char*>(&tl), 4);
            out.write(head_task_types[i].data(), tl);
        }
        uint32_t nl = static_cast<uint32_t>(links.size());
        out.write(reinterpret_cast<const char*>(&nl), 4);
        for (const auto& [cid, hidx] : links) {
            out.write(reinterpret_cast<const char*>(&cid), 8);
            out.write(reinterpret_cast<const char*>(&hidx), 8);
            adapters.at(cid).serialize(out);
        }
    }

    static Xavier12Cpp load_bin(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot read checkpoint: " + path);
        char magic[4];
        in.read(magic, 4);
        if (std::memcmp(magic, "X12C", 4) != 0) throw std::runtime_error("bad X12C magic");
        uint32_t ver = 0, d = 0;
        in.read(reinterpret_cast<char*>(&ver), 4);
        in.read(reinterpret_cast<char*>(&d), 4);
        Xavier12Cpp agent(d);
        agent.discoverer = AutonomousConceptDiscoverer::deserialize(in);
        agent.fast_kv = FastDeltaKVBankD::deserialize(in);
        uint32_t nh = 0;
        in.read(reinterpret_cast<char*>(&nh), 4);
        for (uint32_t i = 0; i < nh; ++i) {
            agent.heads.push_back(SkillEnsemble::deserialize(in));
            uint32_t tl = 0;
            in.read(reinterpret_cast<char*>(&tl), 4);
            std::string tt(tl, '\0');
            in.read(tt.data(), tl);
            agent.head_task_types.push_back(std::move(tt));
        }
        uint32_t nl = 0;
        in.read(reinterpret_cast<char*>(&nl), 4);
        for (uint32_t i = 0; i < nl; ++i) {
            int64_t cid = 0, hidx = 0;
            in.read(reinterpret_cast<char*>(&cid), 8);
            in.read(reinterpret_cast<char*>(&hidx), 8);
            agent.links[cid] = hidx;
            agent.adapters[cid] = AffineAdapter::deserialize(in);
        }
        return agent;
    }
};

}  // namespace x12
