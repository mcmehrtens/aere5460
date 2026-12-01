/// @file
///
/// AERE 5460, Homework 7, Exercise 2. Generates H-, O- and C-grids by the
/// two-surface method, with Hermite interpolation between the inner and
/// outer surfaces so that grid lines leave both walls orthogonally. p and q
/// control how far the orthogonality extends from each wall.
///
/// - H-grid, 101 x 81: between \f$y=0.25+0.25\tanh(6x)\f$ and
///   \f$y=0.7+0.3\tanh(6x)\f$, \f$-0.5\le x\le 0.5\f$.
/// - O-grid, 101 x 81: between the ellipse \f$(\cos\theta, 0.3\sin\theta)\f$
///   and the circle \f$(3\cos\theta, 3\sin\theta)\f$,
///   \f$0\le\theta<2\pi\f$.
/// - C-grid, 101 x 71: between the C-cut and airfoil,
///   \f$x_{in}=1+3[(2i-I-1)/(I-1)]^2\f$, \f$y_{in}=0\f$ for 2 < x < 4,
///   \f$y_{in}=\pm5\sqrt{5}(2-x)^2\sqrt{x-1}/32\f$ for 1 < x < 2, and the
///   half ellipse \f$(4-4\cos\theta, 2\sin\theta)\f$,
///   \f$-\pi/2\le\theta<\pi/2\f$.
///
/// Grids are written with i varying fastest: node (i, j) is row i + Ni * j.

#include "num/csv.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <limits>
#include <mdspan>
#include <numbers>
#include <print>
#include <span>
#include <string_view>
#include <vector>

namespace {

using Grid =
    std::mdspan<double, std::dextents<std::size_t, 2>, std::layout_left>;
using ConstGrid =
    std::mdspan<const double, std::dextents<std::size_t, 2>, std::layout_left>;

/// Fills the grid between the inner (j = 0) and outer (j = Nj - 1) surfaces
/// by Hermite interpolation in j.
///
/// The wall normals are \f$\pm(-\Delta y, \Delta x)\f$, where
/// \f$(\Delta x, \Delta y)\f$ is the tangent along i. Both must point in the
/// direction of increasing j (into the domain at the inner wall, out of it at
/// the outer wall), so `normal_sign` is -1 when i runs counterclockwise around
/// the inner wall (O- and C-grids).
///
/// @param x            holds the inner and outer surfaces on entry and the
///                     grid on exit
/// @param y            holds the inner and outer surfaces on entry and the
///                     grid on exit
/// @param p            extent of orthogonality at the inner surface
/// @param q            extent of orthogonality at the outer surface
/// @param periodic     true if node Ni - 1 duplicates node 0 (O-grid)
/// @param normal_sign  +1 or -1, see above
void two_surface(std::vector<double> &x, std::vector<double> &y, std::size_t Ni,
                 std::size_t Nj, double p, double q, bool periodic,
                 double normal_sign) {
  Grid X{x.data(), Ni, Nj}, Y{y.data(), Ni, Nj};

  for (std::size_t i = 0; i < Ni; ++i) {
    // tangent to both walls; first order at the ends unless periodic
    const std::size_t im = i == 0 ? (periodic ? Ni - 2 : 0) : i - 1;
    const std::size_t ip = i == Ni - 1 ? (periodic ? 1 : Ni - 1) : i + 1;
    const double dxi = X[ip, 0] - X[im, 0];
    const double dyi = Y[ip, 0] - Y[im, 0];
    const double dxo = X[ip, Nj - 1] - X[im, Nj - 1];
    const double dyo = Y[ip, Nj - 1] - Y[im, Nj - 1];

    // unit normals to the inner and outer walls
    const double len_i = std::hypot(dxi, dyi);
    const double len_o = std::hypot(dxo, dyo);
    const double xni = -normal_sign * dyi / len_i;
    const double yni = normal_sign * dxi / len_i;
    const double xno = -normal_sign * dyo / len_o;
    const double yno = normal_sign * dxo / len_o;

    const double xin = X[i, 0], yin = Y[i, 0];
    const double xout = X[i, Nj - 1], yout = Y[i, Nj - 1];

    for (std::size_t j = 1; j < Nj - 1; ++j) {
      const double s = static_cast<double>(j) / (static_cast<double>(Nj) - 1.0);
      const double H1 = 1.0 - 3.0 * s * s + 2.0 * s * s * s;
      const double H2 = 3.0 * s * s - 2.0 * s * s * s;
      const double H3 = s * s * s - 2.0 * s * s + s;
      const double H4 = s * s * s - s * s;
      X[i, j] = xin * H1 + xout * H2 + p * xni * H3 + q * xno * H4;
      Y[i, j] = yin * H1 + yout * H2 + p * yni * H3 + q * yno * H4;
    }
  }
}

struct CellCheck {
  std::size_t folded = 0;
  double min_area = 0.0;
  double max_area = 0.0;
};

/// Counts cells whose signed area differs in sign from cell (0, 0), i.e.
/// cells where grid lines have crossed. Also returns the smallest and largest
/// cell area magnitude.
CellCheck check_cells(const std::vector<double> &x,
                      const std::vector<double> &y, std::size_t Ni,
                      std::size_t Nj) {
  ConstGrid X{x.data(), Ni, Nj}, Y{y.data(), Ni, Nj};
  CellCheck result;
  double sign = 0.0;
  result.min_area = std::numeric_limits<double>::infinity();
  for (std::size_t j = 0; j < Nj - 1; ++j)
    for (std::size_t i = 0; i < Ni - 1; ++i) {
      // half the cross product of the cell diagonals
      const double area =
          0.5 * ((X[i + 1, j + 1] - X[i, j]) * (Y[i, j + 1] - Y[i + 1, j]) -
                 (Y[i + 1, j + 1] - Y[i, j]) * (X[i, j + 1] - X[i + 1, j]));
      if (sign == 0.0)
        sign = area > 0.0 ? 1.0 : -1.0;
      if (sign * area <= 0.0)
        ++result.folded;
      result.min_area = std::min(result.min_area, std::abs(area));
      result.max_area = std::max(result.max_area, std::abs(area));
    }
  return result;
}

} // namespace

int main() {
  const auto base_output_path = std::filesystem::path{HW_SOURCE_DIR} / "data";

  constexpr std::array<std::string_view, 3> name = {"h", "o", "c"};
  constexpr std::array<std::size_t, 3> Ni = {101, 101, 101};
  constexpr std::array<std::size_t, 3> Nj = {81, 81, 71};
  constexpr std::array p = {0.25, 1.5, 0.8};
  constexpr std::array q = {0.25, 1.5, 1.0};
  constexpr std::array periodic = {false, true, false};
  constexpr std::array normal_sign = {1.0, -1.0, -1.0};

  for (std::size_t n = 0; n < name.size(); ++n) {
    std::vector<double> x(Ni[n] * Nj[n]), y(Ni[n] * Nj[n]);
    Grid X{x.data(), Ni[n], Nj[n]}, Y{y.data(), Ni[n], Nj[n]};
    const double I_minus_1 = static_cast<double>(Ni[n]) - 1.0;
    const std::size_t inner = 0, outer = Nj[n] - 1;

    // inner and outer surfaces
    for (std::size_t i = 0; i < Ni[n]; ++i) {
      const double s = static_cast<double>(i) / I_minus_1;
      if (name[n] == "h") {
        const double xs = -0.5 + s;
        X[i, inner] = xs;
        Y[i, inner] = 0.25 + 0.25 * std::tanh(6.0 * xs);
        X[i, outer] = xs;
        Y[i, outer] = 0.7 + 0.3 * std::tanh(6.0 * xs);
      } else if (name[n] == "o") {
        const double theta = 2.0 * std::numbers::pi * s;
        X[i, inner] = std::cos(theta);
        Y[i, inner] = 0.3 * std::sin(theta);
        X[i, outer] = 3.0 * std::cos(theta);
        Y[i, outer] = 3.0 * std::sin(theta);
      } else {
        // i runs from the upper end of the C-cut, around the leading edge,
        // to the lower end
        const double t = 2.0 * s - 1.0;
        const double xs = 1.0 + 3.0 * t * t;
        double ys = 0.0;
        if (xs < 2.0) {
          ys = 5.0 * std::sqrt(5.0) * (2.0 - xs) * (2.0 - xs) *
               std::sqrt(xs - 1.0) / 32.0;
          if (2 * i > Ni[n] - 1)
            ys = -ys;
        }
        X[i, inner] = xs;
        Y[i, inner] = ys;
        const double theta = std::numbers::pi / 2.0 - std::numbers::pi * s;
        X[i, outer] = 4.0 - 4.0 * std::cos(theta);
        Y[i, outer] = 2.0 * std::sin(theta);
      }
    }

    two_surface(x, y, Ni[n], Nj[n], p[n], q[n], periodic[n], normal_sign[n]);
    const CellCheck check = check_cells(x, y, Ni[n], Nj[n]);

    const auto comment = std::format("grid={} Ni={} Nj={} p={} q={}", name[n],
                                     Ni[n], Nj[n], p[n], q[n]);
    const auto path =
        base_output_path / std::format("ex2_{}_grid.csv", name[n]);
    constexpr std::array<std::string_view, 2> names = {"x", "y"};
    const std::array<std::span<const double>, 2> columns = {x, y};
    num::write_output(path, comment, names, columns);

    std::println("=== RUN SUMMARY ===");
    std::println("path = {}", path.string());
    std::println("{}", comment);
    std::println("folded cells = {} min area = {} max area = {}", check.folded,
                 check.min_area, check.max_area);
  }
}
