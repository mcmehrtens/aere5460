/// @file
///
/// AERE 5460, Homework 7, Exercise 3. Reads the H-, O- and C-grids from
/// Exercise 2 and evaluates the metric terms \f$\xi_x\f$, \f$\xi_y\f$,
/// \f$\eta_x\f$ and \f$\eta_y\f$. Tests them by computing
/// \f$v=\partial_x\psi\f$ and \f$u=-\partial_y\psi\f$ for
/// \f$\psi=\sin(\pi y)\sin(\pi x)\f$ and
/// \f$\psi=e^{-(i-1)^2/(I-1)^2}\cos[2\pi(j-1)/(J-1)]\f$. Derivatives across
/// the O- and C-cuts are centered.
///
/// With \f$\Delta\xi=\Delta\eta=1\f$ and the chain rule,
/// \f$J=x_\xi y_\eta-x_\eta y_\xi\f$, \f$\xi_x=y_\eta/J\f$,
/// \f$\eta_x=-y_\xi/J\f$, \f$\xi_y=-x_\eta/J\f$, \f$\eta_y=x_\xi/J\f$, and
/// \f$\psi_x=\xi_x\psi_\xi+\eta_x\psi_\eta\f$,
/// \f$\psi_y=\xi_y\psi_\xi+\eta_y\psi_\eta\f$.

#include "num/csv.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <mdspan>
#include <numbers>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Grid =
    std::mdspan<double, std::dextents<std::size_t, 2>, std::layout_left>;
using ConstGrid =
    std::mdspan<const double, std::dextents<std::size_t, 2>, std::layout_left>;

/// Grid topology. In the O-grid, node Ni - 1 duplicates node 0 (the O-cut).
/// In the C-grid, node (i, 0) on the C-cut coincides with node (Ni - 1 - i,
/// 0).
enum class Topology { H, O, C };

/// Marks no partner across the C-cut.
constexpr std::size_t no_partner = static_cast<std::size_t>(-1);

/// Reads a grid written by Exercise 2.
///
/// @param x filled with x(i, j) on exit
/// @param y filled with y(i, j) on exit
/// @throws std::runtime_error if the file at `path` cannot be opened
void read_grid(const std::filesystem::path &path, std::vector<double> &x,
               std::vector<double> &y) {
  std::ifstream in{path};
  if (!in)
    throw std::runtime_error("cannot open " + path.string());

  x.clear();
  y.clear();
  std::string line;
  std::getline(in, line); // comment
  std::getline(in, line); // column names
  while (std::getline(in, line)) {
    const std::size_t comma = line.find(',');
    x.push_back(std::stod(line.substr(0, comma)));
    y.push_back(std::stod(line.substr(comma + 1)));
  }
}

/// For each i, the index of the node that coincides with (i, 0) across the
/// C-cut, or `no_partner`. The airfoil nodes, the leading edge, and every node
/// of the H- and O-grids have no partner.
std::vector<std::size_t> cut_partners(ConstGrid X, ConstGrid Y,
                                      Topology topology) {
  const std::size_t Ni = X.extent(0);
  std::vector<std::size_t> partner(Ni, no_partner);
  if (topology != Topology::C)
    return partner;
  for (std::size_t i = 0; i < Ni; ++i) {
    const std::size_t k = Ni - 1 - i;
    if (k != i && std::hypot(X[i, 0] - X[k, 0], Y[i, 0] - Y[k, 0]) < 1e-12)
      partner[i] = k;
  }
  return partner;
}

/// \f$\partial f/\partial\xi\f$ with \f$\Delta\xi=1\f$: centered in the
/// interior and across the O-cut, second-order one-sided at the ends of the H-
/// and C-grids.
void d_dxi(ConstGrid f, Grid f_xi, Topology topology) {
  const std::size_t Ni = f.extent(0), Nj = f.extent(1);
  for (std::size_t j = 0; j < Nj; ++j) {
    for (std::size_t i = 1; i < Ni - 1; ++i)
      f_xi[i, j] = 0.5 * (f[i + 1, j] - f[i - 1, j]);

    if (topology == Topology::O) {
      // node Ni - 1 is node 0, so the neighbors of node 0 are 1 and Ni - 2
      f_xi[0, j] = 0.5 * (f[1, j] - f[Ni - 2, j]);
      f_xi[Ni - 1, j] = f_xi[0, j];
    } else {
      f_xi[0, j] = 0.5 * (-f[2, j] + 4.0 * f[1, j] - 3.0 * f[0, j]);
      f_xi[Ni - 1, j] =
          0.5 * (3.0 * f[Ni - 1, j] - 4.0 * f[Ni - 2, j] + f[Ni - 3, j]);
    }
  }
}

/// \f$\partial f/\partial\eta\f$ with \f$\Delta\eta=1\f$: centered in the
/// interior and across the C-cut, second-order one-sided at the walls.
///
/// Across the C-cut, the node below (i, 0) is (partner[i], 1): \f$\eta\f$
/// increases away from the cut on both sides.
void d_deta(ConstGrid f, Grid f_eta, const std::vector<std::size_t> &partner) {
  const std::size_t Ni = f.extent(0), Nj = f.extent(1);
  for (std::size_t i = 0; i < Ni; ++i) {
    for (std::size_t j = 1; j < Nj - 1; ++j)
      f_eta[i, j] = 0.5 * (f[i, j + 1] - f[i, j - 1]);

    if (partner[i] != no_partner)
      f_eta[i, 0] = 0.5 * (f[i, 1] - f[partner[i], 1]);
    else
      f_eta[i, 0] = 0.5 * (-f[i, 2] + 4.0 * f[i, 1] - 3.0 * f[i, 0]);
    f_eta[i, Nj - 1] =
        0.5 * (3.0 * f[i, Nj - 1] - 4.0 * f[i, Nj - 2] + f[i, Nj - 3]);
  }
}

/// Metric terms and Jacobian at every node, stored like the grid.
struct Metrics {
  std::vector<double> xi_x, xi_y, eta_x, eta_y, J;
};

/// Evaluates \f$\xi_x\f$, \f$\xi_y\f$, \f$\eta_x\f$ and \f$\eta_y\f$ at every
/// node of the grid given by `x` and `y`.
Metrics metrics(const std::vector<double> &x, const std::vector<double> &y,
                std::size_t Ni, std::size_t Nj, Topology topology,
                const std::vector<std::size_t> &partner) {
  const std::size_t N = Ni * Nj;
  std::vector<double> x_xi(N), y_xi(N), x_eta(N), y_eta(N);
  ConstGrid X{x.data(), Ni, Nj}, Y{y.data(), Ni, Nj};
  d_dxi(X, Grid{x_xi.data(), Ni, Nj}, topology);
  d_dxi(Y, Grid{y_xi.data(), Ni, Nj}, topology);
  d_deta(X, Grid{x_eta.data(), Ni, Nj}, partner);
  d_deta(Y, Grid{y_eta.data(), Ni, Nj}, partner);

  Metrics m{std::vector<double>(N), std::vector<double>(N),
            std::vector<double>(N), std::vector<double>(N),
            std::vector<double>(N)};
  for (std::size_t n = 0; n < N; ++n) {
    const double J = x_xi[n] * y_eta[n] - x_eta[n] * y_xi[n];
    m.J[n] = J;
    m.xi_x[n] = y_eta[n] / J;
    m.eta_x[n] = -y_xi[n] / J;
    m.xi_y[n] = -x_eta[n] / J;
    m.eta_y[n] = x_xi[n] / J;
  }
  return m;
}

/// Returns \f$(\psi_x, \psi_y)\f$ by the chain rule.
std::pair<std::vector<double>, std::vector<double>>
gradient(const std::vector<double> &psi, const Metrics &m, std::size_t Ni,
         std::size_t Nj, Topology topology,
         const std::vector<std::size_t> &partner) {
  const std::size_t N = Ni * Nj;
  std::vector<double> psi_xi(N), psi_eta(N);
  const ConstGrid Psi{psi.data(), Ni, Nj};
  d_dxi(Psi, Grid{psi_xi.data(), Ni, Nj}, topology);
  d_deta(Psi, Grid{psi_eta.data(), Ni, Nj}, partner);

  std::vector<double> psi_x(N), psi_y(N);
  for (std::size_t n = 0; n < N; ++n) {
    psi_x[n] = m.xi_x[n] * psi_xi[n] + m.eta_x[n] * psi_eta[n];
    psi_y[n] = m.xi_y[n] * psi_xi[n] + m.eta_y[n] * psi_eta[n];
  }
  return {psi_x, psi_y};
}

/// Largest \f$|a_n - b_n|\f$.
double max_diff(const std::vector<double> &a, const std::vector<double> &b) {
  double d = 0.0;
  for (std::size_t n = 0; n < a.size(); ++n)
    d = std::max(d, std::abs(a[n] - b[n]));
  return d;
}

} // namespace

int main() {
  const auto base_output_path = std::filesystem::path{HW_SOURCE_DIR} / "data";
  constexpr double pi = std::numbers::pi;

  constexpr std::array<std::string_view, 3> name = {"h", "o", "c"};
  constexpr std::array topology = {Topology::H, Topology::O, Topology::C};
  constexpr std::array<std::size_t, 3> Ni = {101, 101, 101};
  constexpr std::array<std::size_t, 3> Nj = {81, 81, 71};

  for (std::size_t n = 0; n < name.size(); ++n) {
    std::vector<double> x, y;
    read_grid(base_output_path / std::format("ex2_{}_grid.csv", name[n]), x, y);
    assert(x.size() == Ni[n] * Nj[n]);
    const std::size_t N = x.size();

    const std::vector<std::size_t> partner =
        cut_partners(ConstGrid{x.data(), Ni[n], Nj[n]},
                     ConstGrid{y.data(), Ni[n], Nj[n]}, topology[n]);
    const Metrics m = metrics(x, y, Ni[n], Nj[n], topology[n], partner);

    // test 1: psi = sin(pi y) sin(pi x), exact derivatives known
    std::vector<double> psi1(N), v1_exact(N), u1_exact(N);
    for (std::size_t k = 0; k < N; ++k) {
      psi1[k] = std::sin(pi * y[k]) * std::sin(pi * x[k]);
      v1_exact[k] = pi * std::sin(pi * y[k]) * std::cos(pi * x[k]);
      u1_exact[k] = -pi * std::cos(pi * y[k]) * std::sin(pi * x[k]);
    }
    auto [v1, u1] = gradient(psi1, m, Ni[n], Nj[n], topology[n], partner);
    for (double &u : u1)
      u = -u;

    // test 2: psi given on the grid indices
    std::vector<double> psi2(N);
    Grid Psi2{psi2.data(), Ni[n], Nj[n]};
    for (std::size_t j = 0; j < Nj[n]; ++j)
      for (std::size_t i = 0; i < Ni[n]; ++i) {
        const double a =
            static_cast<double>(i) / (static_cast<double>(Ni[n]) - 1.0);
        const double b =
            static_cast<double>(j) / (static_cast<double>(Nj[n]) - 1.0);
        Psi2[i, j] = std::exp(-a * a) * std::cos(2.0 * pi * b);
      }
    auto [v2, u2] = gradient(psi2, m, Ni[n], Nj[n], topology[n], partner);
    for (double &u : u2)
      u = -u;

    const auto [J_min, J_max] = std::ranges::minmax(m.J);
    const std::size_t cut_nodes =
        static_cast<std::size_t>(std::ranges::count_if(
            partner, [](std::size_t k) { return k != no_partner; }));
    const double v1_err = max_diff(v1, v1_exact);
    const double u1_err = max_diff(u1, u1_exact);

    const auto comment = std::format(
        "grid={} Ni={} Nj={} cut_nodes={} J_min={} J_max={} v1_err={} "
        "u1_err={}",
        name[n], Ni[n], Nj[n], cut_nodes, J_min, J_max, v1_err, u1_err);
    const auto path = base_output_path / std::format("ex3_{}.csv", name[n]);
    constexpr std::array<std::string_view, 14> names = {
        "x",    "y",  "J",  "xi_x",     "xi_y",     "eta_x", "eta_y",
        "psi1", "v1", "u1", "v1_exact", "u1_exact", "v2",    "u2"};
    const std::array<std::span<const double>, 14> columns = {
        x,    y,  m.J, m.xi_x,   m.xi_y,   m.eta_x, m.eta_y,
        psi1, v1, u1,  v1_exact, u1_exact, v2,      u2};
    num::write_output(path, comment, names, columns);

    std::println("=== RUN SUMMARY ===");
    std::println("path = {}", path.string());
    std::println("{}", comment);
  }
}
