// Offline-only batch filter. Input pairs of row-major target poses (float64, m).
// Output per arm: solved, iterations, q[7], FK[16]. Includes the first rejected pair.
#include "pink_ik.hpp"
#include <cmath>
#include <iostream>
using namespace libpytianji;

int main() {
  PinkIKOptions opt;
  opt.position_tolerance = 1e-7;
  opt.orientation_tolerance = 1e-6;
  PinkIKModel model(opt);
  PinkArmVector home{0, .6, 0, -1.7, 0, .3, 0}, q[2]{home, home}, step;
  step.fill(std::acos(-1.) / 300);
  PinkPose target[2];
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  while (std::cin.read(reinterpret_cast<char*>(target), sizeof target)) {
    bool both = true;
    for (int i=0; i<2; ++i) {
      for (double x : target[i]) if (!std::isfinite(x)) return 2;
      PinkArmVector next{};
      PinkIKDiagnostics diag;
      bool ok = model.solve(i, target[i], q[i], step, next, diag);
      auto fk = model.forwardKinematics(i, next);
      double status[]{double(ok), double(diag.iterations)};
      std::cout.write(reinterpret_cast<char*>(status), sizeof status);
      std::cout.write(reinterpret_cast<char*>(next.data()), sizeof next);
      std::cout.write(reinterpret_cast<char*>(fk.data()), sizeof fk);
      both &= ok;
      if (ok) q[i] = next;
    }
    if (!std::cout) return 3;
    if (!both) return 0;
  }
  return std::cin.eof() && std::cin.gcount()==0 ? 0 : 2;
}
