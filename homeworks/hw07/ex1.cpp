/// @file
///
/// AERE 5460, Homework 7, Exercise 1. Generates an r-theta grid between
/// circles of radius 1 and 10, with 101 equi-angular points in \f$\theta\f$
/// and 51 points in r stretched as
/// \f$r(j)=r_{in}+(r_{out}-r_{in})S(j)\f$,
/// \f$S(j)=1-\tanh[2(1-\frac{j}{N_R-1})]/\tanh(2)\f$, \f$j=0,\dots,N_R-1\f$.

#include "num/csv.hpp"
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <mdspan>
#include <numbers>
#include <print>
#include <span>
#include <string_view>
#include <vector>

namespace {

constexpr double r_in = 1.0;
constexpr double r_out = 10.0;
constexpr std::size_t NR = 51;
constexpr std::size_t NT = 101;

using GridExtents = std::extents<std::size_t, NT, NR>;
using Grid = std::mdspan<double, GridExtents, std::layout_left>;

/// Evaluates the stretching function \f$S(j)\f$ for j = 0, ..., n - 1, so that
/// S(0) = 0 and S(n - 1) = 1.
std::vector<double> stretching(std::size_t n) {
  std::vector<double> S(n);
  for (std::size_t j = 0; j < n; ++j)
    S[j] = 1.0 - std::tanh(2.0 * (1.0 - static_cast<double>(j) /
                                            (static_cast<double>(n) - 1.0))) /
                     std::tanh(2.0);
  return S;
}

} // namespace

int main() {
  const auto base_output_path = std::filesystem::path{HW_SOURCE_DIR} / "data";

  std::vector<double> x_vec(NR * NT), y_vec(NR * NT);
  Grid x{x_vec.data()}, y{y_vec.data()};
  std::vector<double> S = stretching(NR);

  std::vector<double> theta(NT);
  for (std::size_t s = 0; s < NT; ++s)
    theta[s] = 2.0 * std::numbers::pi * static_cast<double>(s) /
               (static_cast<double>(NT) - 1.0);

  for (std::size_t j = 0; j < NR; ++j) {
    const double R = (r_out - r_in) * S[j] + r_in;
    for (std::size_t i = 0; i < NT; ++i) {
      x[i, j] = R * std::cos(theta[i]);
      y[i, j] = R * std::sin(theta[i]);
    }
  }

  // x and y are layout_left over (NT, NR): node (i, j) is row i + NT * j
  const auto comment =
      std::format("NT={} NR={} r_in={} r_out={}", NT, NR, r_in, r_out);

  const auto grid_path = base_output_path / "ex1_grid.csv";
  constexpr std::array<std::string_view, 2> grid_names = {"x", "y"};
  const std::array<std::span<const double>, 2> grid_columns = {x_vec, y_vec};
  num::write_output(grid_path, comment, grid_names, grid_columns);

  std::vector<double> j_col(NR);
  for (std::size_t j = 0; j < NR; ++j)
    j_col[j] = static_cast<double>(j);
  const auto stretching_path = base_output_path / "ex1_stretching.csv";
  constexpr std::array<std::string_view, 2> stretching_names = {"j", "S"};
  const std::array<std::span<const double>, 2> stretching_columns = {j_col, S};
  num::write_output(stretching_path, comment, stretching_names,
                    stretching_columns);

  std::println("=== RUN SUMMARY ===");
  std::println("grid = {}", grid_path.string());
  std::println("stretching = {}", stretching_path.string());
  std::println("{}", comment);
  std::println("S(0) = {} S(NR-1) = {}", S.front(), S.back());
  std::println("dr(first) = {} dr(last) = {}", (r_out - r_in) * (S[1] - S[0]),
               (r_out - r_in) * (S[NR - 1] - S[NR - 2]));
}
