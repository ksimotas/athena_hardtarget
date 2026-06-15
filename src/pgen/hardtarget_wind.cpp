//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file hardtarget_wind.cpp
//! \brief Constant SN-like wind/ejecta injection into an ambient medium, with an embedded
//!        hard target and point-mass gravity centered on the hard-target boundary center.
//!
//! This is intentionally close to sn_exp_AMR_s_table2.cpp, but removes the table EOS and
//! homologous ejecta model. The domain starts as ambient gas everywhere; the inner X1
//! boundary injects a constant dense/fast wind state.

// C++ headers
#include <algorithm>  // min, max
#include <cmath>      // sin, cos, sqrt
#include <cstdio>
#include <sstream>    // stringstream
#include <stdexcept>  // runtime_error
#include <string>

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../bvals/bvals.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../globals.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"
#include "../scalars/scalars.hpp"

#if MAGNETIC_FIELDS_ENABLED
#error "This problem generator does not support magnetic fields"
#endif

// outflow condition with diode
void SNOuterX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh);

// constant wind/ejecta injection
void SNInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh);

// point-mass gravity at hard-target center.
// NOTE: this uses the standard user explicit-source signature for this Athena++ branch.
// This branch does not pass hydro fluxes to user source terms, so the energy source is
// the local gravitational work rho*v.g rather than a flux-difference form.
void GravSource(MeshBlock *pmb, const Real time, const Real dt,
                const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
                const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
                AthenaArray<Real> &cons_scalar);

// set time step
Real MyTimeStep(MeshBlock* pmb);

// set refinement condition
int RefinementCondition(MeshBlock *pmb);

namespace {
// ambient medium
Real rho0, p0, gammagas;

// constant injected wind/ejecta state
Real rho_inj, v_inj, p_inj;

// outflow diode
bool diode;

// timestep control
Real smallDt, largeDt, smallDtDuration, cfl_grav;

// point-mass gravity centered on hard target
Real GM_target, eps_soft2;
Real Xt, Yt, Zt;      // Cartesian target center
Real target_radius;   // hard-target boundary radius

// refinement near the hard target / bow shock
Real refine_drho_frac;
Real refine_target_radius;       // only look for bow-shock gradients within this radius
Real refine_target_force_radius; // always refine active gas close to target surface

constexpr int I_EJ = 0; // ejecta/wind tracer

// Softened point-mass potential at a Cartesian position.
static inline Real PointMassPhiCart(const Real X, const Real Y, const Real Z) {
  if (GM_target == 0.0) return 0.0;
  const Real dx = X - Xt;
  const Real dy = Y - Yt;
  const Real dz = Z - Zt;
  return -GM_target/std::sqrt(dx*dx + dy*dy + dz*dz + eps_soft2);
}

// Same potential, evaluated from spherical-polar grid coordinates.
static inline Real PointMassPhiSph(const Real r, const Real th, const Real ph) {
  const Real sth = std::sin(th);
  const Real X = r*sth*std::cos(ph);
  const Real Y = r*sth*std::sin(ph);
  const Real Z = r*std::cos(th);
  return PointMassPhiCart(X, Y, Z);
}
} // namespace

//========================================================================================
//! \fn void Mesh::InitUserMeshData(ParameterInput *pin)
//! \brief Read problem parameters and enroll boundary/source/refinement functions.
//========================================================================================
void Mesh::InitUserMeshData(ParameterInput *pin) {
  // ambient medium properties
  rho0 = pin->GetOrAddReal("problem", "rho0", 1.0);
  p0   = pin->GetOrAddReal("problem", "p0", 1.0);

  // constant injected wind/ejecta state
  rho_inj = pin->GetReal("problem", "rho_inj");
  v_inj   = pin->GetReal("problem", "v_inj");
  p_inj   = pin->GetReal("problem", "p_inj");

  // thermal EOS parameter, retained from original file for diagnostics/consistency
  gammagas = pin->GetReal("hydro", "gamma");

  // use diode condition for outflow
  diode = pin->GetOrAddBoolean("problem", "diode", false);

  // point-mass gravity at hard-target center
  GM_target = pin->GetReal("problem", "GM_target");

  // Hard-target center is specified in spherical-polar grid coordinates.
  // Convert once to Cartesian coordinates for the gravity vector.
  Real bcr  = pin->GetOrAddReal("problem", "boundary_center_x1", 0.0);
  Real bct  = pin->GetOrAddReal("problem", "boundary_center_x2", 0.0);
  Real bcp  = pin->GetOrAddReal("problem", "boundary_center_x3", 0.0);
  Real brad = pin->GetOrAddReal("problem", "boundary_radius", 0.0);
  target_radius = brad;
  Xt = bcr*std::sin(bct)*std::cos(bcp);
  Yt = bcr*std::sin(bct)*std::sin(bcp);
  Zt = bcr*std::cos(bct);

  // Softening avoids a singular source if a non-boundary cell approaches the target center.
  // Default is 10% of hard-target radius.
  Real eps = pin->GetOrAddReal("problem", "grav_soft", 0.1*brad);
  eps_soft2 = eps*eps;

  // timestep controls
  smallDt         = pin->GetOrAddReal("problem", "smallDt", 0.0);
  largeDt         = pin->GetOrAddReal("problem", "largeDt", HUGE_NUMBER);
  smallDtDuration = pin->GetOrAddReal("problem", "smallDtDuration", 0.0);
  cfl_grav        = pin->GetOrAddReal("problem", "cfl_grav", 0.3);

  // refinement near the hard target / bow shock.
  // refine_target_force_radius keeps the surface accumulation layer resolved even
  // before a large density jump has formed. refine_target_radius limits gradient-based
  // refinement to the target neighborhood rather than the injected wind front.
  refine_drho_frac = pin->GetOrAddReal("problem", "refine_drho_frac", 0.1);
  refine_target_force_radius = pin->GetOrAddReal("problem", "refine_target_force_radius",
                                                 1.5*target_radius);
  refine_target_radius = pin->GetOrAddReal("problem", "refine_target_radius",
                                           4.0*target_radius);

  // tell Athena++ to use our user-defined boundaries and source term
  EnrollUserBoundaryFunction(BoundaryFace::outer_x1, SNOuterX1);
  EnrollUserBoundaryFunction(BoundaryFace::inner_x1, SNInnerX1);
  EnrollUserExplicitSourceFunction(GravSource);

  // set timestep and refinement condition
  EnrollUserTimeStepFunction(MyTimeStep);
  if (adaptive) EnrollUserRefinementCondition(RefinementCondition);

  if (Globals::my_rank == 0) {
    std::printf("### InitUserMeshData: constant wind + hard-target gravity build=%s %s\n",
                __DATE__, __TIME__);
    std::printf("### ambient: rho0=%e p0=%e; wind: rho_inj=%e v_inj=%e p_inj=%e\n",
                rho0, p0, rho_inj, v_inj, p_inj);
    std::printf("### gravity: GM_target=%e target=(%e,%e,%e) Rtarget=%e eps2=%e\n",
                GM_target, Xt, Yt, Zt, target_radius, eps_soft2);
    std::printf("### refinement: drho_frac=%e force_radius=%e target_radius=%e\n",
                refine_drho_frac, refine_target_force_radius, refine_target_radius);
    std::fflush(stdout);
  }

  return;
}

//========================================================================================
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//! \brief Initialize ambient medium everywhere. The wind/ejecta enters only through
//!        the inner X1 boundary.
//========================================================================================
void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie; ++i) {
        // ambient medium everywhere
        phydro->u(IDN,k,j,i) = rho0;
        phydro->u(IM1,k,j,i) = 0.0;
        phydro->u(IM2,k,j,i) = 0.0;
        phydro->u(IM3,k,j,i) = 0.0;
        phydro->u(IEN,k,j,i) = peos->EgasFromRhoP(rho0, p0);

        if (pscalars != nullptr) {
          pscalars->s(I_EJ,k,j,i) = 0.0;
        }
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void SNOuterX1()
//! \brief Downstream outflow boundary with optional diode condition.
void SNOuterX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int i=1; i<=ngh; ++i) {
        // let gas outflow freely
        prim(IDN,k,j,iu+i) = prim(IDN,k,j,iu);
        prim(IVY,k,j,iu+i) = prim(IVY,k,j,iu);
        prim(IVZ,k,j,iu+i) = prim(IVZ,k,j,iu);
        prim(IPR,k,j,iu+i) = prim(IPR,k,j,iu);

        // prevent gas from entering through the outer radial boundary
        if (diode && prim(IVX,k,j,iu) < 0.0) {
          prim(IVX,k,j,iu+i) = 0.0;
        } else {
          prim(IVX,k,j,iu+i) = prim(IVX,k,j,iu);
        }

        if (pmb->pscalars != nullptr) {
          pmb->pscalars->r(I_EJ,k,j,iu+i) = pmb->pscalars->r(I_EJ,k,j,iu);
        }
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void SNInnerX1()
//! \brief Inner boundary injects constant SN-like wind/ejecta state.
void SNInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int i=1; i<=ngh; ++i) {
        prim(IDN,k,j,il-i) = rho_inj;
        prim(IVX,k,j,il-i) = v_inj;   // radial, outward
        prim(IVY,k,j,il-i) = 0.0;
        prim(IVZ,k,j,il-i) = 0.0;
        prim(IPR,k,j,il-i) = p_inj;

        if (pmb->pscalars != nullptr) {
          pmb->pscalars->r(I_EJ,k,j,il-i) = 1.0;
        }
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void GravSource()
//! \brief Softened point-mass gravity toward the hard-target center.
//!
//! Momentum is updated from the analytic acceleration, projected onto the local spherical
//! basis. This Athena++ branch's user explicit-source hook does not provide hydro fluxes,
//! so the energy source is the local gravitational work density rho*v.g.
void GravSource(MeshBlock *pmb, const Real time, const Real dt,
                const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
                const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
                AthenaArray<Real> &cons_scalar) {
  Coordinates *pco = pmb->pcoord;

  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    const Real ph = pco->x3v(k);
    const Real sph = std::sin(ph);
    const Real cph = std::cos(ph);
    for (int j=pmb->js; j<=pmb->je; ++j) {
      const Real th = pco->x2v(j);
      const Real sth = std::sin(th);
      const Real cth = std::cos(th);
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        // The hard-target boundary owns these cells.
        if (pco->IsBoundaryCell(k,j,i)) continue;

        const Real r = pco->x1v(i);
        const Real X = r*sth*cph;
        const Real Y = r*sth*sph;
        const Real Z = r*cth;

        const Real dX = Xt - X;
        const Real dY = Yt - Y;
        const Real dZ = Zt - Z;
        const Real d2 = dX*dX + dY*dY + dZ*dZ + eps_soft2;
        const Real fac = GM_target/(d2*std::sqrt(d2));

        const Real gX = fac*dX;
        const Real gY = fac*dY;
        const Real gZ = fac*dZ;

        // Project Cartesian acceleration onto the local spherical basis.
        const Real g_r  =  gX*sth*cph + gY*sth*sph + gZ*cth;
        const Real g_th =  gX*cth*cph + gY*cth*sph - gZ*sth;
        const Real g_ph = -gX*sph     + gY*cph;

        const Real rho = prim(IDN,k,j,i);
        const Real vr  = prim(IVX,k,j,i);
        const Real vth = prim(IVY,k,j,i);
        const Real vph = prim(IVZ,k,j,i);

        // Momentum source: rho*g.
        cons(IM1,k,j,i) += dt*rho*g_r;
        cons(IM2,k,j,i) += dt*rho*g_th;
        cons(IM3,k,j,i) += dt*rho*g_ph;

        // Energy source: local gravitational work. This is less exactly conservative than
        // the flux-based potential-difference form, but it matches this branch's public
        // user-source interface and is the appropriate compile-safe smoke-test version.
        cons(IEN,k,j,i) += dt*rho*(vr*g_r + vth*g_th + vph*g_ph);
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn Real MyTimeStep()
//! \brief Original early-time timestep cap plus an optional gravity acceleration limiter.
Real MyTimeStep(MeshBlock *pmb) {
  Real time = pmb->pmy_mesh->time;
  Real dt = largeDt;

  if (time < smallDtDuration && smallDt > 0.0) {
    dt = std::min(dt, smallDt);
  }

  if (cfl_grav > 0.0 && GM_target > 0.0) {
    Coordinates *pco = pmb->pcoord;
    for (int k=pmb->ks; k<=pmb->ke; ++k) {
      Real ph = pco->x3v(k), sph = std::sin(ph), cph = std::cos(ph);
      for (int j=pmb->js; j<=pmb->je; ++j) {
        Real th = pco->x2v(j), sth = std::sin(th), cth = std::cos(th);
        for (int i=pmb->is; i<=pmb->ie; ++i) {
          if (pco->IsBoundaryCell(k,j,i)) continue;

          Real r = pco->x1v(i);
          Real X = r*sth*cph;
          Real Y = r*sth*sph;
          Real Z = r*cth;
          Real d2 = SQR(Xt-X) + SQR(Yt-Y) + SQR(Zt-Z) + eps_soft2;
          Real gmag = GM_target/d2;
          if (gmag <= 0.0) continue;

          Real dx = std::min(pco->dx1f(i),
                             std::min(r*pco->dx2f(j), r*sth*pco->dx3f(k)));
          dt = std::min(dt, cfl_grav*std::sqrt(dx/gmag));
        }
      }
    }
  }

  return dt;
}

//----------------------------------------------------------------------------------------
//! \fn int RefinementCondition()
//! \brief Refine the hard-target neighborhood: force refinement near the target surface
//!        and refine density gradients in the bow shock / accumulation layer.
int RefinementCondition(MeshBlock *pmb) {
  // Keep the inner-X1 injection block coarse, as in the original SN problem generator.
  if (pmb->loc.lx1 == 0) return -1;

  AthenaArray<Real> &u = pmb->phydro->u;
  Coordinates *pco = pmb->pcoord;

  bool near_target = false;
  bool force_surface_refine = false;
  Real maxgrad = 0.0;

  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    Real ph = pco->x3v(k), sph = std::sin(ph), cph = std::cos(ph);
    for (int j=pmb->js; j<=pmb->je; ++j) {
      Real th = pco->x2v(j), sth = std::sin(th), cth = std::cos(th);
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        if (pco->IsBoundaryCell(k,j,i)) continue;

        Real r = pco->x1v(i);
        Real X = r*sth*cph;
        Real Y = r*sth*sph;
        Real Z = r*cth;
        Real d = std::sqrt(SQR(X-Xt) + SQR(Y-Yt) + SQR(Z-Zt));

        if (d <= refine_target_radius) near_target = true;

        // Keep the immediate exterior of the hard target refined so the dense
        // accumulation layer is not lost before it becomes a large gradient.
        if (d >= target_radius && d <= refine_target_force_radius) {
          force_surface_refine = true;
        }

        // Do not refine unrelated structures such as the injected wind front; use
        // density gradients only inside the hard-target neighborhood.
        if (d > refine_target_radius) continue;

        const Real rho_here = u(IDN,k,j,i);
        auto update_grad_with = [&](int kn, int jn, int in) {
          const Real rho_nb = u(IDN,kn,jn,in);
          const Real denom = std::max(std::max(std::abs(rho_here), std::abs(rho_nb)),
                                      static_cast<Real>(1.0e-99));
          maxgrad = std::max(maxgrad, std::abs(rho_nb - rho_here)/denom);
        };

        if (i > pmb->is) update_grad_with(k,j,i-1);
        if (i < pmb->ie) update_grad_with(k,j,i+1);
        if (j > pmb->js) update_grad_with(k,j-1,i);
        if (j < pmb->je) update_grad_with(k,j+1,i);
        if (k > pmb->ks) update_grad_with(k-1,j,i);
        if (k < pmb->ke) update_grad_with(k+1,j,i);
      }
    }
  }

  if (force_surface_refine) return 1;
  if (maxgrad > refine_drho_frac) return 1;

  // Outside the target neighborhood, or once the target region is smooth, derefine.
  if (!near_target || maxgrad < 0.25*refine_drho_frac) return -1;
  return 0;
}