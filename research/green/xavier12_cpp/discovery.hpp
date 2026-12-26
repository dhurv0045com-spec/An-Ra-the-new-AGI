#pragma once

#include "tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace x12 {

struct ConceptManifold {
    int64_t concept_id = -1;
    std::vector<double> center;   // [dim]
    MatD cov;                     // [dim, dim]
    MatD inv_cov;                 // [dim, dim]
    double mahal_radius = 7.5;
    double euclid_radius = 7.5;
    int64_t wave = 0;
    int64_t parent_id = -1;       // -1 = top-level
    int64_t version = 1;
    std::string task_type = "binary";
    size_t out_dim = 2;

    double mahal_dist_row(const float* x) const {
        const size_t d = center.size();
        double diff[64];
        for (size_t i = 0; i < d; ++i) diff[i] = static_cast<double>(x[i]) - center[i];
        double acc = 0.0;
        for (size_t i = 0; i < d; ++i) {
            double row_s = 0.0;
            const double* ic = inv_cov.row(i);
            for (size_t j = 0; j < d; ++j) row_s += ic[j] * diff[j];
            acc += diff[i] * row_s;
        }
        return std::sqrt(std::max(0.0, acc));
    }

    double euclid_dist_row(const float* x) const {
        const size_t d = center.size();
        double acc = 0.0;
        for (size_t i = 0; i < d; ++i) {
            double df = static_cast<double>(x[i]) - center[i];
            acc += df * df;
        }
        return std::sqrt(acc);
    }

    void serialize(std::ostream& out) const {
        out.write(reinterpret_cast<const char*>(&concept_id), 8);
        uint32_t d = static_cast<uint32_t>(center.size());
        out.write(reinterpret_cast<const char*>(&d), 4);
        out.write(reinterpret_cast<const char*>(center.data()), d * sizeof(double));
        out.write(reinterpret_cast<const char*>(cov.data.data()), cov.data.size() * sizeof(double));
        out.write(reinterpret_cast<const char*>(inv_cov.data.data()), inv_cov.data.size() * sizeof(double));
        out.write(reinterpret_cast<const char*>(&mahal_radius), 8);
        out.write(reinterpret_cast<const char*>(&euclid_radius), 8);
        out.write(reinterpret_cast<const char*>(&wave), 8);
        out.write(reinterpret_cast<const char*>(&parent_id), 8);
        out.write(reinterpret_cast<const char*>(&version), 8);
        uint32_t tl = static_cast<uint32_t>(task_type.size());
        out.write(reinterpret_cast<const char*>(&tl), 4);
        out.write(task_type.data(), tl);
        uint32_t od = static_cast<uint32_t>(out_dim);
        out.write(reinterpret_cast<const char*>(&od), 4);
    }

    static ConceptManifold deserialize(std::istream& in) {
        ConceptManifold m;
        in.read(reinterpret_cast<char*>(&m.concept_id), 8);
        uint32_t d = 0;
        in.read(reinterpret_cast<char*>(&d), 4);
        m.center.resize(d);
        m.cov = MatD(d, d);
        m.inv_cov = MatD(d, d);
        in.read(reinterpret_cast<char*>(m.center.data()), d * sizeof(double));
        in.read(reinterpret_cast<char*>(m.cov.data.data()), m.cov.data.size() * sizeof(double));
        in.read(reinterpret_cast<char*>(m.inv_cov.data.data()), m.inv_cov.data.size() * sizeof(double));
        in.read(reinterpret_cast<char*>(&m.mahal_radius), 8);
        in.read(reinterpret_cast<char*>(&m.euclid_radius), 8);
        in.read(reinterpret_cast<char*>(&m.wave), 8);
        in.read(reinterpret_cast<char*>(&m.parent_id), 8);
        in.read(reinterpret_cast<char*>(&m.version), 8);
        uint32_t tl = 0;
        in.read(reinterpret_cast<char*>(&tl), 4);
        m.task_type.assign(tl, '\0');
        in.read(m.task_type.data(), tl);
        uint32_t od = 0;
        in.read(reinterpret_cast<char*>(&od), 4);
        m.out_dim = od;
        return m;
    }
};

struct AutonomousConceptDiscoverer {
    static constexpr double BASE_RADIUS = 7.5;
    static constexpr double SHRINKAGE = 0.45;
    static constexpr double RIDGE = 1e-2;

    size_t dim = 16;
    std::vector<ConceptManifold> manifolds;
    int64_t next_wave = 0;

    explicit AutonomousConceptDiscoverer(size_t d = 16) : dim(d) {}

    static std::vector<double> col_mean(const MatD& x) {
        std::vector<double> m(x.cols, 0.0);
        if (x.rows == 0) return m;
        for (size_t i = 0; i < x.rows; ++i) {
            const double* r = x.row(i);
            for (size_t j = 0; j < x.cols; ++j) m[j] += r[j];
        }
        double inv = 1.0 / static_cast<double>(x.rows);
        for (double& v : m) v *= inv;
        return m;
    }

    static double median_val(std::vector<double> v) {
        if (v.empty()) return 0.0;
        size_t n = v.size();
        std::nth_element(v.begin(), v.begin() + n / 2, v.end());
        double hi = v[n / 2];
        if (n % 2 == 1) return hi;
        std::nth_element(v.begin(), v.begin() + (n / 2 - 1), v.end());
        return 0.5 * (v[n / 2 - 1] + hi);
    }

    static std::tuple<MatD, MatD, double> fit_regularized_cov(const MatD& grp, double shrinkage_override = -1.0) {
        const size_t d = grp.cols;
        if (grp.rows < 4) {
            MatD I = MatD::eye(d);
            return {I, I, 0.0};
        }
        auto mu = col_mean(grp);
        MatD emp(d, d, 0.0);
        double denom = static_cast<double>(std::max<size_t>(1, grp.rows - 1));
        for (size_t i = 0; i < grp.rows; ++i) {
            double z[64];
            const double* r = grp.row(i);
            for (size_t j = 0; j < d; ++j) z[j] = r[j] - mu[j];
            for (size_t a = 0; a < d; ++a) {
                for (size_t b = 0; b < d; ++b) emp(a, b) += z[a] * z[b];
            }
        }
        double tr = 0.0;
        for (size_t a = 0; a < d; ++a) {
            for (size_t b = 0; b < d; ++b) emp(a, b) /= denom;
            tr += emp(a, a);
        }
        double iso_var = std::max(1e-4, tr) / static_cast<double>(d);
        double alpha = shrinkage_override;
        if (alpha < 0.0) {
            auto [evals, _] = eigh_sym(emp);
            for (double& e : evals) e = std::max(1e-6, e);
            double med = std::max(1e-5, median_val(evals));
            alpha = (evals.back() / med > 2.2) ? 0.18 : SHRINKAGE;
        }
        MatD cov(d, d, 0.0);
        for (size_t a = 0; a < d; ++a) {
            for (size_t b = 0; b < d; ++b) {
                cov(a, b) = (1.0 - alpha) * emp(a, b) + ((a == b) ? (alpha * iso_var + RIDGE) : 0.0);
            }
        }
        auto ch = cholesky_inv_logdet(cov);
        if (!ch.ok) {
            MatD I = MatD::eye(d);
            return {I, I, 0.0};
        }
        return {cov, ch.inv, ch.logdet};
    }

    static double mahal_d_row(const double* x, const std::vector<double>& c, const MatD& inv_cov) {
        const size_t d = c.size();
        double diff[64];
        for (size_t i = 0; i < d; ++i) diff[i] = x[i] - c[i];
        double acc = 0.0;
        for (size_t i = 0; i < d; ++i) {
            double s = 0.0;
            const double* r = inv_cov.row(i);
            for (size_t j = 0; j < d; ++j) s += r[j] * diff[j];
            acc += diff[i] * s;
        }
        return std::sqrt(std::max(0.0, acc));
    }

    static size_t estimate_k(const MatD& x) {
        const size_t n = x.rows, d = x.cols;
        if (n < 64) return 1;
        auto mu = col_mean(x);
        MatD cov(d, d, 0.0);
        for (size_t i = 0; i < n; ++i) {
            double z[64];
            for (size_t j = 0; j < d; ++j) z[j] = x(i, j) - mu[j];
            for (size_t a = 0; a < d; ++a) {
                for (size_t b = 0; b < d; ++b) cov(a, b) += z[a] * z[b];
            }
        }
        double inv_n = 1.0 / static_cast<double>(n);
        for (double& v : cov.data) v *= inv_n;
        auto [evals, _] = eigh_sym(cov);
        double floor_v = std::max(1e-5, median_val(evals));
        double mp_edge = floor_v * std::pow(1.0 + std::sqrt(static_cast<double>(d) / static_cast<double>(n)), 2.0) * 1.22;
        size_t excess = 0;
        for (double e : evals) if (e > mp_edge) ++excess;
        size_t k = 1 + excess;
        return std::max<size_t>(1, std::min({k, n / 32, size_t(32)}));
    }

    static std::pair<std::vector<std::vector<double>>, std::vector<size_t>> kmeans_pp_em(
        const MatD& x, size_t k, uint64_t seed
    ) {
        const size_t n = x.rows, d = x.cols;
        if (k <= 1 || n == 0) {
            return {{col_mean(x)}, std::vector<size_t>(n, 0)};
        }
        Rng rng(seed);
        std::vector<std::vector<double>> best_centers;
        double best_err = std::numeric_limits<double>::infinity();

        auto sq_dist = [&](const double* a, const std::vector<double>& b) {
            double s = 0.0;
            for (size_t j = 0; j < d; ++j) {
                double df = a[j] - b[j];
                s += df * df;
            }
            return s;
        };

        for (int restart = 0; restart < 6; ++restart) {
            std::vector<std::vector<double>> centers;
            size_t i0 = rng.uniform_idx(n);
            centers.emplace_back(x.row(i0), x.row(i0) + d);
            for (size_t ci = 1; ci < k; ++ci) {
                std::vector<double> dists(n);
                double sum_d = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    double mn = std::numeric_limits<double>::infinity();
                    for (const auto& c : centers) mn = std::min(mn, sq_dist(x.row(i), c));
                    dists[i] = mn;
                    sum_d += mn;
                }
                if (sum_d <= 1e-12) break;
                double r = rng.uniform01() * sum_d;
                double acc = 0.0;
                size_t pick = n - 1;
                for (size_t i = 0; i < n; ++i) {
                    acc += dists[i];
                    if (acc >= r) { pick = i; break; }
                }
                centers.emplace_back(x.row(pick), x.row(pick) + d);
            }
            std::vector<size_t> labels(n, 0);
            for (int it = 0; it < 24; ++it) {
                size_t m = centers.size();
                std::vector<size_t> counts(m, 0);
                std::vector<std::vector<double>> sums(m, std::vector<double>(d, 0.0));
                for (size_t i = 0; i < n; ++i) {
                    size_t best_c = 0;
                    double best_d = std::numeric_limits<double>::infinity();
                    for (size_t c = 0; c < m; ++c) {
                        double dd = sq_dist(x.row(i), centers[c]);
                        if (dd < best_d) { best_d = dd; best_c = c; }
                    }
                    labels[i] = best_c;
                    counts[best_c]++;
                    for (size_t j = 0; j < d; ++j) sums[best_c][j] += x(i, j);
                }
                std::vector<std::vector<double>> updated;
                double max_move = 0.0;
                for (size_t c = 0; c < m; ++c) {
                    if (counts[c] == 0) continue;
                    double inv = 1.0 / static_cast<double>(counts[c]);
                    for (size_t j = 0; j < d; ++j) sums[c][j] *= inv;
                    if (counts[c] > 0 && updated.size() == c) {
                        for (size_t j = 0; j < d; ++j) max_move = std::max(max_move, std::abs(sums[c][j] - centers[c][j]));
                    } else {
                        max_move = 1.0;
                    }
                    updated.push_back(std::move(sums[c]));
                }
                bool same_size = (updated.size() == centers.size());
                centers = std::move(updated);
                if (same_size && max_move < 1e-4) break;
            }
            double err = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double mn = std::numeric_limits<double>::infinity();
                for (const auto& c : centers) mn = std::min(mn, sq_dist(x.row(i), c));
                err += mn;
            }
            err /= static_cast<double>(n);
            if (err < best_err) {
                best_err = err;
                best_centers = std::move(centers);
            }
        }

        const size_t m = best_centers.size();
        std::vector<size_t> labels(n, 0);
        for (size_t i = 0; i < n; ++i) {
            size_t bc = 0;
            double bd = std::numeric_limits<double>::infinity();
            for (size_t c = 0; c < m; ++c) {
                double dd = sq_dist(x.row(i), best_centers[c]);
                if (dd < bd) { bd = dd; bc = c; }
            }
            labels[i] = bc;
        }
        if (m <= 1) return {best_centers, labels};

        // Lightweight shrinkage EM-GMM refinement
        std::vector<MatD> inv_covs(m);
        std::vector<double> log_dets(m, 0.0), weights(m, 0.0);
        for (size_t c = 0; c < m; ++c) {
            std::vector<size_t> idx;
            for (size_t i = 0; i < n; ++i) if (labels[i] == c) idx.push_back(i);
            MatD grp = (idx.size() >= 8) ? x.select_rows(idx) : x;
            auto [cov, icov, ld] = fit_regularized_cov(grp);
            inv_covs[c] = std::move(icov);
            log_dets[c] = ld;
            weights[c] = std::max(1.0, static_cast<double>(idx.size())) / static_cast<double>(n);
        }

        MatD resp(n, m, 0.0);
        for (int it = 0; it < 10; ++it) {
            for (size_t i = 0; i < n; ++i) {
                double mx = -std::numeric_limits<double>::infinity();
                for (size_t c = 0; c < m; ++c) {
                    double md = mahal_d_row(x.row(i), best_centers[c], inv_covs[c]);
                    double lp = std::log(std::max(1e-6, weights[c])) - 0.5 * (md * md + log_dets[c]);
                    resp(i, c) = lp;
                    if (lp > mx) mx = lp;
                }
                double s = 0.0;
                for (size_t c = 0; c < m; ++c) { resp(i, c) = std::exp(resp(i, c) - mx); s += resp(i, c); }
                double inv_s = 1.0 / s;
                for (size_t c = 0; c < m; ++c) resp(i, c) *= inv_s;
            }
            std::vector<double> nk(m, 0.0);
            for (size_t i = 0; i < n; ++i) for (size_t c = 0; c < m; ++c) nk[c] += resp(i, c);
            double min_nk = *std::min_element(nk.begin(), nk.end());
            if (min_nk < 8.0) break;

            double max_move = 0.0;
            for (size_t c = 0; c < m; ++c) {
                weights[c] = nk[c] / static_cast<double>(n);
                std::vector<double> nm(d, 0.0);
                for (size_t i = 0; i < n; ++i) {
                    double r = resp(i, c);
                    for (size_t j = 0; j < d; ++j) nm[j] += r * x(i, j);
                }
                for (size_t j = 0; j < d; ++j) {
                    nm[j] /= nk[c];
                    max_move = std::max(max_move, std::abs(nm[j] - best_centers[c][j]));
                }
                best_centers[c] = std::move(nm);
            }
            for (size_t i = 0; i < n; ++i) {
                size_t bc = 0;
                for (size_t c = 1; c < m; ++c) if (resp(i, c) > resp(i, bc)) bc = c;
                labels[i] = bc;
            }
            if (max_move < 1e-3) break;

            for (size_t c = 0; c < m; ++c) {
                MatD emp(d, d, 0.0);
                for (size_t i = 0; i < n; ++i) {
                    double r = resp(i, c);
                    double df[64];
                    for (size_t j = 0; j < d; ++j) df[j] = x(i, j) - best_centers[c][j];
                    for (size_t a = 0; a < d; ++a) for (size_t b = 0; b < d; ++b) emp(a, b) += r * df[a] * df[b];
                }
                double tr = 0.0;
                for (size_t a = 0; a < d; ++a) {
                    for (size_t b = 0; b < d; ++b) emp(a, b) /= std::max(1.0, nk[c]);
                    tr += emp(a, a);
                }
                double iso = std::max(1e-4, tr) / static_cast<double>(d);
                auto [evals, _] = eigh_sym(emp);
                double med = std::max(1e-5, median_val(evals));
                double alpha = (evals.back() / med > 2.2) ? 0.18 : SHRINKAGE;
                MatD cov(d, d, 0.0);
                for (size_t a = 0; a < d; ++a) {
                    for (size_t b = 0; b < d; ++b) cov(a, b) = (1.0 - alpha) * emp(a, b) + ((a == b) ? (alpha * iso + RIDGE) : 0.0);
                }
                auto ch = cholesky_inv_logdet(cov);
                if (ch.ok) {
                    inv_covs[c] = std::move(ch.inv);
                    log_dets[c] = ch.logdet;
                }
            }
        }
        return {best_centers, labels};
    }

    static std::pair<bool, std::vector<double>> find_bimodal_axis(const MatD& grp) {
        if (grp.rows < 64) return {false, {}};
        const size_t n = grp.rows, d = grp.cols;
        auto mu = col_mean(grp);
        MatD cov(d, d, 0.0);
        for (size_t i = 0; i < n; ++i) {
            double z[64];
            for (size_t j = 0; j < d; ++j) z[j] = grp(i, j) - mu[j];
            for (size_t a = 0; a < d; ++a) for (size_t b = 0; b < d; ++b) cov(a, b) += z[a] * z[b];
        }
        double inv_n = 1.0 / static_cast<double>(n);
        for (double& v : cov.data) v *= inv_n;
        auto [evals, evecs] = eigh_sym(cov);
        double med = std::max(1e-5, median_val(evals));
        double best_bc = 0.0;
        std::vector<double> best_vec;
        for (size_t j = 0; j < d; ++j) {
            if (evals[j] < 0.2 * med) continue;
            double m2 = 0.0, m3 = 0.0, m4 = 0.0;
            std::vector<double> proj(n);
            for (size_t i = 0; i < n; ++i) {
                double p = 0.0;
                for (size_t k = 0; k < d; ++k) p += (grp(i, k) - mu[k]) * evecs(k, j);
                proj[i] = p;
                m2 += p * p;
            }
            double sd = std::sqrt(std::max(1e-10, m2 * inv_n));
            for (double p : proj) {
                double z = p / sd;
                double z2 = z * z;
                m3 += z2 * z;
                m4 += z2 * z2;
            }
            double skew = m3 * inv_n;
            double kurt = m4 * inv_n;
            double bc = (skew * skew + 1.0) / std::max(kurt, 1e-4);
            if (kurt < 1.85 && bc > 0.62 && bc > best_bc) {
                best_bc = bc;
                best_vec.assign(d, 0.0);
                for (size_t k = 0; k < d; ++k) best_vec[k] = evecs(k, j);
            }
        }
        return {!best_vec.empty(), best_vec};
    }

    static bool is_bimodal_or_collinear(const MatD& grp) {
        if (grp.rows < 64) return false;
        if (find_bimodal_axis(grp).first) return true;
        const size_t n = grp.rows, d = grp.cols;
        auto mu = col_mean(grp);
        MatD cov(d, d, 0.0);
        for (size_t i = 0; i < n; ++i) {
            double z[64];
            for (size_t j = 0; j < d; ++j) z[j] = grp(i, j) - mu[j];
            for (size_t a = 0; a < d; ++a) for (size_t b = 0; b < d; ++b) cov(a, b) += z[a] * z[b];
        }
        double inv_n = 1.0 / static_cast<double>(n);
        for (double& v : cov.data) v *= inv_n;
        auto [evals, evecs] = eigh_sym(cov);
        double med = std::max(1e-5, median_val(evals));
        double top = evals.back();
        if (top < 5.0 * med) return false;
        double m2 = 0.0, m3 = 0.0, m4 = 0.0;
        std::vector<double> proj(n);
        for (size_t i = 0; i < n; ++i) {
            double p = 0.0;
            for (size_t k = 0; k < d; ++k) p += (grp(i, k) - mu[k]) * evecs(k, d - 1);
            proj[i] = p;
            m2 += p * p;
        }
        double sd = std::sqrt(std::max(1e-10, m2 * inv_n));
        for (double p : proj) {
            double z = p / sd;
            m3 += z * z * z;
            m4 += z * z * z * z;
        }
        double skew = m3 * inv_n, kurt = m4 * inv_n;
        double bc = (skew * skew + 1.0) / std::max(kurt, 1e-4);
        return (top > 6.0 * med && kurt < 2.65) || (bc > 0.56 && top > 5.0 * med);
    }

    static std::vector<std::vector<double>> partition(const MatD& x, int max_depth = 3, int depth = 0) {
        size_t k = estimate_k(x);
        if (k == 1 && depth < max_depth) {
            auto [found, bvec] = find_bimodal_axis(x);
            if (found) {
                auto mu = col_mean(x);
                std::vector<double> proj(x.rows);
                for (size_t i = 0; i < x.rows; ++i) {
                    double p = 0.0;
                    for (size_t j = 0; j < x.cols; ++j) p += (x(i, j) - mu[j]) * bvec[j];
                    proj[i] = p;
                }
                double med = median_val(proj);
                std::vector<size_t> i0, i1;
                for (size_t i = 0; i < x.rows; ++i) ((proj[i] <= med) ? i0 : i1).push_back(i);
                if (i0.size() >= 32 && i1.size() >= 32) {
                    auto p0 = partition(x.select_rows(i0), max_depth, depth + 1);
                    auto p1 = partition(x.select_rows(i1), max_depth, depth + 1);
                    p0.insert(p0.end(), p1.begin(), p1.end());
                    return p0;
                }
            }
        }
        auto [centers, labels] = kmeans_pp_em(x, k, 12110ULL + static_cast<uint64_t>(depth) * 31ULL);
        if (depth >= max_depth || centers.empty()) return centers;
        std::vector<std::vector<double>> out;
        for (size_t c = 0; c < centers.size(); ++c) {
            std::vector<size_t> idx;
            for (size_t i = 0; i < x.rows; ++i) if (labels[i] == c) idx.push_back(i);
            if (idx.size() < 32) continue;
            if (idx.size() < x.rows) {
                MatD grp = x.select_rows(idx);
                if (is_bimodal_or_collinear(grp)) {
                    auto sub = partition(grp, max_depth, depth + 1);
                    if (sub.size() > 1) {
                        out.insert(out.end(), sub.begin(), sub.end());
                        continue;
                    }
                }
            }
            out.push_back(centers[c]);
        }
        if (out.empty()) out.push_back(col_mean(x));
        return out;
    }

    std::vector<int64_t> route(const MatF& x, bool use_mahal = true) const {
        const size_t n = x.rows;
        std::vector<int64_t> out(n, -1);
        if (manifolds.empty()) return out;

        double max_r = 0.0;
        for (const auto& m : manifolds) {
            if (m.parent_id < 0) max_r = std::max(max_r, use_mahal ? m.mahal_radius : m.euclid_radius);
        }
        const double stride = max_r + 2.0;

        for (size_t i = 0; i < n; ++i) {
            const float* row = x.row(i);
            double best_score = std::numeric_limits<double>::infinity();
            int64_t best_id = -1;
            for (const auto& m : manifolds) {
                if (m.parent_id >= 0) continue;
                double d = use_mahal ? m.mahal_dist_row(row) : m.euclid_dist_row(row);
                double r = use_mahal ? m.mahal_radius : m.euclid_radius;
                if (d <= r) {
                    double sc = d + static_cast<double>(m.wave) * stride;
                    if (sc < best_score) {
                        best_score = sc;
                        best_id = m.concept_id;
                    }
                }
            }
            double best_child_d = std::numeric_limits<double>::infinity();
            for (const auto& m : manifolds) {
                if (m.parent_id < 0) continue;
                double d = use_mahal ? m.mahal_dist_row(row) : m.euclid_dist_row(row);
                double r = use_mahal ? m.mahal_radius : m.euclid_radius;
                if (d <= r && d < best_child_d) {
                    best_child_d = d;
                    best_id = m.concept_id;
                }
            }
            out[i] = best_id;
        }
        return out;
    }

    std::vector<int64_t> discover(const MatF& x, size_t min_cluster_size = 32) {
        auto r = route(x);
        std::vector<size_t> nov_idx;
        for (size_t i = 0; i < x.rows; ++i) if (r[i] < 0) nov_idx.push_back(i);
        if (nov_idx.size() < min_cluster_size) return {};
        MatD novel = to_double(x.select_rows(nov_idx));
        auto centers = partition(novel);
        const size_t nc = centers.size();
        std::vector<std::vector<size_t>> clusters(nc);
        for (size_t i = 0; i < novel.rows; ++i) {
            size_t bc = 0;
            double bd = std::numeric_limits<double>::infinity();
            for (size_t c = 0; c < nc; ++c) {
                double s = 0.0;
                for (size_t j = 0; j < dim; ++j) {
                    double df = novel(i, j) - centers[c][j];
                    s += df * df;
                }
                if (s < bd) { bd = s; bc = c; }
            }
            if (std::sqrt(bd) <= std::max(BASE_RADIUS, 10.0)) clusters[bc].push_back(i);
        }
        int64_t wave = next_wave;
        std::vector<int64_t> found;
        for (size_t c = 0; c < nc; ++c) {
            if (clusters[c].size() < min_cluster_size) continue;
            MatD grp = novel.select_rows(clusters[c]);
            auto mu = col_mean(grp);
            auto [cov, icov, _] = fit_regularized_cov(grp);
            std::vector<double> md(grp.rows);
            for (size_t i = 0; i < grp.rows; ++i) md[i] = mahal_d_row(grp.row(i), mu, icov);
            double qm = (grp.rows >= 16) ? quantile_vec(md, 0.99) : BASE_RADIUS;
            double m_rad = std::min(BASE_RADIUS, std::max(5.8, qm * 1.25));
            ConceptManifold m;
            m.concept_id = static_cast<int64_t>(manifolds.size());
            m.center = std::move(mu);
            m.cov = std::move(cov);
            m.inv_cov = std::move(icov);
            m.mahal_radius = m_rad;
            m.euclid_radius = BASE_RADIUS;
            m.wave = wave;
            m.parent_id = -1;
            found.push_back(m.concept_id);
            manifolds.push_back(std::move(m));
        }
        if (!found.empty()) ++next_wave;
        return found;
    }

    int64_t discover_nested(
        int64_t parent_id,
        const MatF& x,
        const std::vector<uint8_t>* surprise_mask = nullptr,
        size_t min_points = 24,
        double radius_scale = 1.15
    ) {
        if (parent_id < 0 || static_cast<size_t>(parent_id) >= manifolds.size()) {
            throw std::runtime_error("invalid parent_id");
        }
        auto r = route(x);
        std::vector<size_t> cand_idx;
        for (size_t i = 0; i < x.rows; ++i) {
            if (r[i] == parent_id && (!surprise_mask || (*surprise_mask)[i])) cand_idx.push_back(i);
        }
        if (cand_idx.size() < min_points) return -1;
        MatD cand = to_double(x.select_rows(cand_idx));
        auto mu = col_mean(cand);
        auto [cov, icov, _] = fit_regularized_cov(cand, 0.25);
        std::vector<double> md(cand.rows), ed(cand.rows);
        for (size_t i = 0; i < cand.rows; ++i) {
            md[i] = mahal_d_row(cand.row(i), mu, icov);
            double s = 0.0;
            for (size_t j = 0; j < dim; ++j) {
                double df = cand(i, j) - mu[j];
                s += df * df;
            }
            ed[i] = std::sqrt(s);
        }
        const auto& parent = manifolds[static_cast<size_t>(parent_id)];
        double m_rad = std::min(quantile_vec(md, 0.96) * radius_scale, parent.mahal_radius * 0.78);
        double e_rad = std::min(quantile_vec(ed, 0.96) * radius_scale, parent.euclid_radius * 0.78);
        ConceptManifold child;
        child.concept_id = static_cast<int64_t>(manifolds.size());
        child.center = std::move(mu);
        child.cov = std::move(cov);
        child.inv_cov = std::move(icov);
        child.mahal_radius = m_rad;
        child.euclid_radius = e_rad;
        child.wave = next_wave++;
        child.parent_id = parent_id;
        int64_t cid = child.concept_id;
        manifolds.push_back(std::move(child));
        return cid;
    }

    void serialize(std::ostream& out) const {
        uint32_t d = static_cast<uint32_t>(dim);
        uint32_t nm = static_cast<uint32_t>(manifolds.size());
        out.write(reinterpret_cast<const char*>(&d), 4);
        out.write(reinterpret_cast<const char*>(&next_wave), 8);
        out.write(reinterpret_cast<const char*>(&nm), 4);
        for (const auto& m : manifolds) m.serialize(out);
    }

    static AutonomousConceptDiscoverer deserialize(std::istream& in) {
        uint32_t d = 0, nm = 0;
        in.read(reinterpret_cast<char*>(&d), 4);
        AutonomousConceptDiscoverer disc(d);
        in.read(reinterpret_cast<char*>(&disc.next_wave), 8);
        in.read(reinterpret_cast<char*>(&nm), 4);
        disc.manifolds.reserve(nm);
        for (uint32_t i = 0; i < nm; ++i) disc.manifolds.push_back(ConceptManifold::deserialize(in));
        return disc;
    }
};

}  // namespace x12
