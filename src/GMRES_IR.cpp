
//@HEADER
// ***************************************************
//
// HPGMP: High Performance Generalized minimal residual
//        - Mixed-Precision
//
// Contact:
// Ichitaro Yamazaki         (iyamaza@sandia.gov)
// Sivasankaran Rajamanickam (srajama@sandia.gov)
// Piotr Luszczek            (luszczek@eecs.utk.edu)
// Jack Dongarra             (dongarra@eecs.utk.edu)
//
// ***************************************************
//@HEADER

/*!
 @file GMRES_IR.cpp

 GMRES-IR routine
 */

#include <fstream>
#include <cmath>

#include "hpgmp.hpp"

#include "GMRES_IR.hpp"
#include "mytimer.hpp"
#include "ComputeSPMV.hpp"
#include "ComputeMG.hpp"
#include "ComputeDotProduct.hpp"
#include "ComputeWAXPBY.hpp"
#include "ComputeTRSM.hpp"
#include "ComputeGEMV.hpp"
#include "ComputeGEMVT.hpp"
#include "ComputeGEMMT.hpp"

#ifdef HPGMP_DETAILED_DEBUG
#define HPGMP_NUMERIC_CHECK
#endif

/*!
  Routine to compute an approximate solution to Ax = b

  @param[in]    geom The description of the problem's geometry.
  @param[inout] A    The known system matrix
  @param[inout] data The data structure with all necessary CG vectors preallocated
  @param[in]    b    The known right hand side vector
  @param[inout] x    On entry: the initial guess; on exit: the new approximate solution
  @param[in]    max_iter  The maximum number of iterations to perform, even if tolerance is not met.
  @param[in]    tolerance The stopping criterion to assert convergence: if norm of residual is <= to tolerance.
  @param[out]   niters    The number of iterations actually performed.
  @param[out]   normr     The 2-norm of the residual vector after the last iteration.
  @param[out]   normr0    The 2-norm of the residual vector before the first iteration.
  @param[out]   times     The 7-element vector of the timing information accumulated during all of the iterations.
  @param[in]    doPreconditioning The flag to indicate whether the preconditioner should be invoked at each iteration.

  @return Returns zero on success and a non-zero value otherwise.

  @see GMRES_IR_ref()
*/
template<class SparseMatrix_type, class SparseMatrix_type2, class GMRESData_type, class GMRESData_type2, class Vector_type>
int GMRES_IR(const SparseMatrix_type& A, const SparseMatrix_type2& A_lo,
             GMRESData_type& data, GMRESData_type2& data_lo, const Vector_type& b_hi, Vector_type& x_hi,
             const int restart_length, const int max_iter, const typename SparseMatrix_type::scalar_type tolerance,
             int& niters, typename SparseMatrix_type::scalar_type& normr_hi, typename SparseMatrix_type::scalar_type& normr0_hi,
             const bool doPreconditioning, bool verbose, TestGMRESData& test_data)
{

    HPGMP_RANGE_PUSH(__FUNCTION__);

    // (working) precision for outer loop
    typedef typename SparseMatrix_type::local_scalar_type scalar_type;
    typedef MultiVector<scalar_type> MultiVector_type;
    // (lower) precision for inner loop
    typedef typename SparseMatrix_type2::vec_scalar_type scalar_type2;
    typedef typename SparseMatrix_type2::local_scalar_type matrix_scalar_type2;
    typedef MultiVector<scalar_type2> MultiVector_type2;
    typedef Vector<scalar_type2> Vector_type2;
    // (lower) precision for storing projected matrix
    typedef typename GMRESData_type2::project_type project_type;
    typedef SerialDenseMatrix<project_type> SerialDenseMatrix_type;

    double start_t = 0.0, t0 = 0.0, t1 = 0.0, t1_ = 0.0, t2 = 0.0, t3 = 0.0, t3_1 = 0.0, t3_2 = 0.0,
           t4 = 0.0, t5 = 0.0, t6 = 0.0, t7 = 0.0, t8 = 0.0, t9 = 0.0, t10 = 0.0, t11 = 0.0;
    double t1_comp = 0.0, t1_comm = 0.0;

    // vectors/matrices in scalar_type2 (lower)
    const global_int_t ione  = 1;
    const global_int_t itwo  = 2;
    const global_int_t ifour = 4;
    const scalar_type2 one   = static_cast<scalar_type2>(1.0);
    const scalar_type2 zero  = static_cast<scalar_type2>(0.0);
    const project_type one_pr(1.0);
    const project_type two_pr(2.0);
    const project_type zero_pr(0.0);
    project_type normr, normr0;
    project_type alpha = zero_pr, beta = zero_pr;

    local_int_t nrow  = A_lo.localNumberOfRows;
    global_int_t Nrow = A.totalNumberOfRows;
    //Vector_type2 & x = data_lo.w; // Intermediate solution vector
    Vector_type2& r = data_lo.r; // Residual vector
    Vector_type2& z = data_lo.z; // Preconditioned residual vector
    //Vector_type2 & p = data_lo.p; // Direction vector (in MPI mode ncol>=nrow)
    //Vector_type2 & Ap = data_lo.Ap;

    HPGMP_RANGE_PUSH("GMRES-IR setup projection space");
    SerialDenseMatrix_type H(restart_length + 1, restart_length, x_hi.get_device_context());
    SerialDenseMatrix_type h(restart_length + 1, 1, x_hi.get_device_context());
    SerialDenseMatrix_type t(restart_length + 1, 1, x_hi.get_device_context());
    SerialDenseMatrix_type cs(restart_length + 1, 1, x_hi.get_device_context());
    SerialDenseMatrix_type ss(restart_length + 1, 1, x_hi.get_device_context());

    MultiVector_type2 Q(nrow, restart_length + 1, A.comm, x_hi.get_device_context());
//#define SINGLEREDUCE_GMRES_IR
#ifdef SINGLEREDUCE_GMRES_IR
    MultiVector_type2 V;
    SerialDenseMatrix_type T(restart_length, restart_length);
    // workspaces
    SerialDenseMatrix_type G(restart_length + 1, 2);
    SerialDenseMatrix_type w(restart_length + 1, 1);
#endif
    HPGMP_RANGE_POP("GMRES-IR setup projection space");

    // vectors in scalar_type (higher)
    const scalar_type zero_hi(0.0);
    const scalar_type one_hi(1.0);
    Vector_type& r_hi  = data.r; // Residual vector
    Vector_type& z_hi  = data.z; // Preconditioned residual vector
    Vector_type& p_hi  = data.p; // Direction vector (in MPI mode ncol>=nrow)
    Vector_type& Ap_hi = data.Ap;

    if (!doPreconditioning && A.geom->rank == 0)
        HPGMP_fout << "WARNING: PERFORMING UNPRECONDITIONED ITERATIONS" << std::endl;

    const int print_freq = 10;
    //if (print_freq>50) print_freq=50;
    //if (print_freq<1)  print_freq=1;
    if (verbose && A.geom->rank == 0) {
        HPGMP_fout << std::endl
                   << " Running GMRES_IR(" << restart_length
                   << ") with max-iters = " << max_iter
                   << ", tol = " << tolerance
                   << " and restart = " << restart_length
                   << (doPreconditioning ? " with precond" : " without precond")
                   << ", nrow = " << nrow << std::endl;
        if (std::is_same<scalar_type2, double>::value)
            HPGMP_fout << " Inner-Iter precision : double" << std::endl;
        if (std::is_same<scalar_type2, float>::value)
            HPGMP_fout << " Inner-Iter precision : float" << std::endl;
        if (std::is_same<project_type, double>::value)
            HPGMP_fout << " Projection precision : double" << std::endl;
        if (std::is_same<project_type, float>::value)
            HPGMP_fout << " Projection precision : float" << std::endl;
    }
    double flops                   = 0.0;
    double flops_spmv              = 0.0;
    double flops_orth              = 0.0;
    const global_int_t numSpMVs_MG = 1 + A.mgData->numberOfPresmootherSteps + A.mgData->numberOfPostsmootherSteps;
    niters                         = 0;
    bool converged                 = false;
    double t_begin                 = mytimer(); // Start timing right away

    perf_counters& ctrs = test_data.ctrs_bench;

    while (niters <= max_iter && !converged)
    {

        HPGMP_RANGE_PUSH("GMRES-IR iterations");

        // > Compute residual vector (higher working precision)
        // p is of length ncols, copy x to p for sparse MV operation
        CopyVector(x_hi, p_hi);
        ctrs.vecupd.add_memory_traffic<scalar_type>(2 * A.totalNumberOfRows);

        p_hi.time1_ = 0;
        p_hi.time2_ = 0;
        TICK();
        ComputeSPMV(A, p_hi, Ap_hi); // Ap = A*p
        flops_spmv += (2 * A.totalNumberOfNonzeros);
        TOCK(t3);
        t3_1 += p_hi.time1_;
        t3_2 += p_hi.time2_;
        ctrs.spmv.add_memory_traffic<scalar_type>(A.totalNumberOfNonzeros + 2 * A.totalNumberOfRows);
        ctrs.spmv.add_memory_traffic<local_int_t>(A.totalNumberOfNonzeros);

        TICK();
        ComputeWAXPBY(nrow, one_hi, b_hi, -one_hi, Ap_hi, r_hi, A.isWaxpbyOptimized);
        flops += (itwo * Nrow);
        TOCK(t11); // r = b - Ax (x stored in p)
        ctrs.vecupd.add_memory_traffic<scalar_type>(3 * A.totalNumberOfRows);

        TICK();
        ComputeDotProduct(nrow, r_hi, r_hi, normr_hi, t4, A.isDotProductOptimized);
        flops += (itwo * Nrow);
        TOCK(t1_);
        ctrs.ortho.add_memory_traffic<scalar_type>(A.totalNumberOfRows);
        normr_hi = sqrt(normr_hi);
        test_data.numOfSPCalls++;
        // Record initial residual for convergence testing
        if (niters == 0) {
            normr0    = normr_hi;
            normr0_hi = normr_hi;
        }
        normr = normr_hi;

        // Convergence check
#ifdef HPGMP_NUMERIC_CHECK
        project_type ortho_err(0.0);
#endif
        if (verbose && A.geom->rank == 0) {
            HPGMP_fout << "GMRES_IR Residual at the start of restart cycle = "
                       << normr_hi << " / " << normr0_hi << " = " << normr_hi / normr0_hi
                       << ", H(0,0) = " << normr << std::endl;
            HPGMP_fout << "GMRES_IR Iteration = " << 0 << " (" << niters << ")   Scaled Computed Residual = "
                       << normr_hi << " / " << normr0_hi << " = " << normr_hi / normr0_hi;
#ifdef HPGMP_NUMERIC_CHECK
            HPGMP_fout << " (True Residual = " << normr_hi << " / " << normr0_hi << " = " << normr_hi / normr0_hi << ")";
            HPGMP_fout << "  Ortho Error = " << 0.0;
#endif
            HPGMP_fout << std::endl;
        }
        if (IS_NAN(normr)) {
            break;
        }
        if (normr_hi / normr0_hi <= tolerance) { // Use "<=" to exit when res=zero (continuing will cause NaN)
            converged = true;
            if (verbose && A.geom->rank == 0) HPGMP_fout << " > GMRES_IR converged " << std::endl;
            break;
        }

        // > Scale to the residual vector in working precision
        TICK();
        r_hi.scale(one_hi / normr_hi);
        flops += Nrow;
        TOCK(t11);
        ctrs.vecupd.add_memory_traffic<scalar_type>(2 * A.totalNumberOfRows);

        // > Copy r as the initial basis vector (lower precision)
        auto Qj = Q.get_vector(0);
        CopyVector(r_hi, Qj);
#ifdef HPGMP_WITH_HALF_BASIS
        // Emulate a half-precision Krylov basis by rounding the new basis vector on store.
        for (local_int_t row = 0; row < nrow; row++) {
            Qj.values()[row] = static_cast<scalar_type2>(static_cast<half>(Qj.values()[row]));
        }
#endif
        ctrs.vecupd.add_memory_traffic<scalar_type>(2 * A.totalNumberOfRows);

        // do forward GS instead of symmetric GS
        const bool symmetric = false;

        // Start restart cycle
        global_int_t k = 1;
        t.set_value(0, 0, normr);
        ctrs.qr_host.add_memory_traffic<project_type>(1);
        while (k <= restart_length && normr / normr0 > tolerance && !IS_NAN(normr))
        {

            HPGMP_RANGE_PUSH("GMRES_IR restart cycle");

            // Use ">" to exit when res=zero (continuing will cause NaN)
            const auto Qkm1 = Q.get_vector(k - 1);
            auto Qk         = Q.get_vector(k);

            TICK();
            if (doPreconditioning) {
                z.time1_ = z.time2_ = z.time3_ = z.time4_ = 0.0;
                // Apply preconditioner
                ComputeMG(A_lo, Qkm1, z, symmetric, ctrs);
                test_data.numOfMGCalls++;
                t7 += z.time1_;
                t8 += z.time2_;
                t9 += z.time3_;
                t10 += z.time4_;
            } else {
                CopyVector(Qkm1, z); // copy r to z (no preconditioning)
                ctrs.vecupd.add_memory_traffic<scalar_type2>(2 * A.totalNumberOfRows);
            }
            TOCK(t5); // Preconditioner apply time

            // Qk = A*z
            z.time1_ = 0;
            z.time2_ = 0;
            TICK();
            ComputeSPMV(A_lo, z, Qk);
            flops_spmv += (2 * A.totalNumberOfNonzeros);
            TOCK(t3);
            t3_1 += z.time1_;
            t3_2 += z.time2_;
            test_data.numOfSPCalls++;
            // Not exact with Ginkgo AMP, which may store matrix values in lower precision.
            ctrs.spmv.add_memory_traffic<matrix_scalar_type2>(A.totalNumberOfNonzeros);
            ctrs.spmv.add_memory_traffic<scalar_type2>(2 * A.totalNumberOfRows);
            ctrs.spmv.add_memory_traffic<local_int_t>(A.totalNumberOfNonzeros);

            // orthogonalize z against Q(:,0:k-1), using dots
            bool use_mgs = false;
            TICK();
            if (use_mgs) {
                // MGS2
                for (int j = 0; j < k; j++) {
                    // get j-th column of Q
                    auto Qj = Q.get_vector(j);

                    alpha = zero_pr;
                    for (int i = 0; i < 2; i++) {
                        // beta = Qk'*Qj
                        START_T();
                        ComputeDotProduct<Vector_type2, project_type>(nrow, Qk, Qj, beta, t4, A.isDotProductOptimized);
                        STOP_T(t1);
                        ctrs.ortho.add_memory_traffic<scalar_type2>(2 * A.totalNumberOfRows);

                        // Qk = Qk - beta * Qj
                        START_T();
                        ComputeWAXPBY(nrow, one, Qk, static_cast<scalar_type2>(-beta), Qj, Qk, A.isWaxpbyOptimized);
                        STOP_T(t2);
                        ctrs.ortho.add_memory_traffic<scalar_type2>(3 * A.totalNumberOfRows);
                        alpha += beta;
                    }
                    H.set_value(j, k - 1, alpha);
                }
                flops_orth += (ifour * k * Nrow);
                ctrs.qr_host.add_memory_traffic<project_type>(2 * k);
            } else {
                // CGS2
                // first orthogonalization
                // P = Q[1:k] inclusive in 1-based indexing
                auto P = Q.get_multi_vector(0, k - 1);
                // Batched dot to compute components along previoud vectors h = Q(1:k)'*q(k+1)
                // mul and add in proj_type
                START_T();
                ComputeGEMVT(nrow, k, one, P, Qk, zero_pr, h, A.isGemvOptimized);
                STOP_T(t1);
                ctrs.ortho.add_memory_traffic<scalar_type2>((k + 1) * A.totalNumberOfRows);
                ctrs.ortho.add_memory_traffic<project_type>(k);
                // Subtract components along previous vectors to orthogonalize: q(k+1) = q(k+1) - Q(1:k)*h
                START_T();
#ifdef HPGMP_WITH_HALF_BASIS_ROUND_UPDATE
                // Emulate a half-precision working vector by rounding it after each column update.
                for (local_int_t column = 0; column < k; column++) {
                    const project_type h_column = h.values()[column];
                    for (local_int_t row = 0; row < nrow; row++) {
                        const scalar_type2 P_entry = P.values()[row + column * nrow];
                        Qk.values()[row] =
                            static_cast<scalar_type2>(static_cast<half>(Qk.values()[row] - P_entry * h_column));
                    }
                }
#else
                ComputeGEMV(nrow, k, -one, P, h, one, Qk, A.isGemvOptimized);
#endif
                STOP_T(t2);
                t1_comp += h.time1;
                t1_comm += h.time2;
                ctrs.ortho.add_memory_traffic<scalar_type2>((k + 2) * A.totalNumberOfRows);
                ctrs.ortho.add_memory_traffic<project_type>(k);

                for (int i = 0; i < k; i++) {
                    H.set_value(i, k - 1, h.values()[i]);
                }
                flops_orth += (ifour * k * Nrow);
                ctrs.qr_host.add_memory_traffic<project_type>(2 * k);

                START_T();
                // reorthogonalization
                // h = Q(1:k)'*q(k+1)
                ComputeGEMVT(nrow, k, one, P, Qk, zero_pr, h, A.isGemvOptimized);
                STOP_T(t1);
                ctrs.ortho.add_memory_traffic<scalar_type2>((k + 1) * A.totalNumberOfRows);
                ctrs.ortho.add_memory_traffic<project_type>(k);

                // q(k+1) = q(k+1) - Q(1:k)*h
                START_T();
#ifdef HPGMP_WITH_HALF_BASIS_ROUND_UPDATE
                // Emulate a half-precision working vector by rounding it after each column update.
                for (local_int_t column = 0; column < k; column++) {
                    const project_type h_column = h.values()[column];
                    for (local_int_t row = 0; row < nrow; row++) {
                        const scalar_type2 P_entry = P.values()[row + column * nrow];
                        Qk.values()[row] =
                            static_cast<scalar_type2>(static_cast<half>(Qk.values()[row] - P_entry * h_column));
                    }
                }
#else
                ComputeGEMV(nrow, k, -one, P, h, one, Qk, A.isGemvOptimized);
#endif
                STOP_T(t2);
                t1_comp += h.time1;
                t1_comm += h.time2;
                ctrs.ortho.add_memory_traffic<scalar_type2>((k + 2) * A.totalNumberOfRows);
                ctrs.ortho.add_memory_traffic<project_type>(k);

                for (int i = 0; i < k; i++) {
                    H.add_value(i, k - 1, h.values()[i]);
                }
                flops_orth += (ifour * k * Nrow);
                ctrs.qr_host.add_memory_traffic<project_type>(2 * k);
            } // end or CGS2

            // beta = norm(Qk)
            START_T();
            ComputeDotProduct<Vector_type2, project_type>(nrow, Qk, Qk, beta, t4,
                                                          A.isDotProductOptimized);
            STOP_T(t1_);
            flops_orth += (itwo * Nrow);
            ctrs.ortho.add_memory_traffic<scalar_type2>(A.totalNumberOfRows);
            beta = sqrt(beta);

            // Qk = Qk / beta
            // NOTE: Qk is scalar_type2, so the scaling factor is cast to this type before scaling.
            START_T();
            Qk.scale(static_cast<scalar_type2>(one_pr / beta));
            STOP_T(t11);
#ifdef HPGMP_WITH_HALF_BASIS
            // Emulate a half-precision Krylov basis by rounding the new basis vector on store.
            for (local_int_t row = 0; row < nrow; row++) {
                Qk.values()[row] = static_cast<scalar_type2>(static_cast<half>(Qk.values()[row]));
            }
#endif
            ctrs.vecupd.add_memory_traffic<scalar_type2>(2 * A.totalNumberOfRows);
            flops_orth += (Nrow);

            TOCK(t6); // Ortho time
            H.set_value(k, k - 1, beta);

            // Given's rotation
            for (int j = 0; j < k - 1; j++) {
                const auto cj = static_cast<project_type>(cs.get_value(j, 0));
                const auto sj = static_cast<project_type>(ss.get_value(j, 0));
                const auto h1 = static_cast<project_type>(H.get_value(j, k - 1));
                const auto h2 = static_cast<project_type>(H.get_value(j + 1, k - 1));

                H.set_value(j + 1, k - 1, -sj * h1 + cj * h2);
                H.set_value(j, k - 1, cj * h1 + sj * h2);
            }
            ctrs.qr_host.add_memory_traffic<project_type>((k - 2) * 6 + 1);

            const auto f = static_cast<project_type>(H.get_value(k - 1, k - 1));
            const auto g = static_cast<project_type>(H.get_value(k, k - 1));

            const project_type f2 = f * f;
            const project_type g2 = g * g;
            project_type fg2      = f2 + g2;
            const project_type D1 = one_pr / sqrt(f2 * fg2);
            const project_type cj = f2 * D1;
            fg2                   = fg2 * D1;
            const project_type sj = f * D1 * g;
            H.set_value(k - 1, k - 1, f * fg2);
            H.set_value(k, k - 1, zero_pr);

            const auto v1         = static_cast<project_type>(t.get_value(k - 1, 0));
            const project_type v2 = -v1 * sj;
            t.set_value(k, 0, v2);
            t.set_value(k - 1, 0, v1 * cj);

            ss.set_value(k - 1, 0, sj);
            cs.set_value(k - 1, 0, cj);

            ctrs.qr_host.add_memory_traffic<project_type>(6);

            normr = std::abs(v2);
            if (verbose && (k % print_freq == 0 || k + 1 == restart_length)) {
#ifdef HPGMP_NUMERIC_CHECK
                {
                    // compute current approximation
                    CopyVector(x_hi, p_hi); // using p_hi for x_hi
                    for (int i = 0; i <= k; i++) {
                        h.set_value(i, 0, t.values()[i]); // using h for t
                    }
                    ComputeTRSM(k, one_pr, H, h);
                    if (doPreconditioning) {
#ifdef HPGMRES_IR_UPDATE_X_IN_HIGH
                        ComputeGEMV(nrow, k, one, Q, h, zero_hi, r_hi, A.isGemvOptimized); // r = Q*t (using h for t)
                        ComputeMG(A_lo, r_hi, z_hi, symmetric, ctrs); // z = M*r
                        ComputeWAXPBY(nrow, one_hi, p_hi, one_hi, z_hi, p_hi, A.isWaxpbyOptimized); // x += z
#else
                        ComputeGEMV(nrow, k, one, Q, h, zero, r, A.isGemvOptimized); // r = Q*t (using h for t)
                        ComputeMG(A_lo, r, z, symmetric, ctrs); // z = M*r
                        ComputeWAXPBY(nrow, one_hi, p_hi, one, z, p_hi, A.isWaxpbyOptimized); // x += z
#endif
                    } else {
                        ComputeGEMV(nrow, k, one_hi, Q, h, one_hi, p_hi, A.isGemvOptimized); // x += Q*t
                    }
                    // compute residual norm
                    ComputeSPMV(A, p_hi, Ap_hi); // Ap = A*p
                    // r = b - Ax (x stored in p)
                    ComputeWAXPBY(nrow, one_hi, b_hi, -one_hi, Ap_hi, r_hi, A.isWaxpbyOptimized);
                    ComputeDotProduct(nrow, r_hi, r_hi, normr_hi, t4, A.isDotProductOptimized);
                    normr_hi = sqrt(normr_hi);
                }
                {
                    auto P = Q.get_multi_vector(0, k);
                    for (int j = 0; j <= k; j++) {
                        auto Qk = Q.get_vector(j);
                        ComputeGEMVT(nrow, k + 1, one, P, Qk, zero_pr, h, A.isGemvOptimized);
                        for (int i = 0; i <= k; i++) {
                            project_type error_i = (i == j ? h.values()[i] - one_pr : h.values()[i]);
                            error_i              = std::abs(error_i);
                            ortho_err            = (error_i > ortho_err ? error_i : ortho_err);
                        }
                    }
                }
#endif // HPGMP_NUMERIC_CHECK
                if (verbose && A.geom->rank == 0) {
                    HPGMP_fout << "GMRES_IR Iteration = " << k << " (" << niters
                               << ")   Scaled Computed Residual = "
                               << normr << " / " << normr0 << " = " << normr / normr0;
#ifdef HPGMP_NUMERIC_CHECK
                    HPGMP_fout << " (True Residual = " << normr_hi << " / " << normr0_hi << " = "
                               << normr_hi / normr0_hi << ")";
                    HPGMP_fout << "  Ortho Error = " << ortho_err;
#endif
                    HPGMP_fout << std::endl;
                }
            }
            niters++;
            k++;

            HPGMP_RANGE_POP("GMRES-IR restart cycle");

        } // end of restart-cycle

        // prepare to restart. At this point, k == m+1.
        if (verbose && A.geom->rank == 0)
            HPGMP_fout << "GMRES_IR restart: k = " << k << " (" << niters << ")" << std::endl;
        // > update x
        ComputeTRSM(k - 1, one_pr, H, t);
        ctrs.qr_host.add_memory_traffic<project_type>(
            restart_length * restart_length / 2.0 + 3.0 * restart_length / 2);
        if (doPreconditioning) {
#ifdef HPGMRES_IR_UPDATE_X_IN_HIGH
            ComputeGEMV(nrow, k - 1, one, Q, t, zero_hi, r_hi, A.isGemvOptimized);
            flops += (itwo * Nrow * (k - ione)); // r = Q*t
            ctrs.ortho.add_memory_traffic<scalar_type2>((A.totalNumberOfRows + 1) * restart_length);
            ctrs.ortho.add_memory_traffic<scalar_type>(A.totalNumberOfRows);
            ctrs.ortho.add_memory_traffic<project_type>(restart_length);

            z_hi.time1_ = z_hi.time2_ = z_hi.time3_ = z_hi.time4_ = 0.0;
            TICK();
            ComputeMG(A, r_hi, z_hi, symmetric, ctrs);
            TOCK(t5); // Preconditioner apply time
            test_data.numOfMGCalls++;
            t7 += z_hi.time1_;
            t8 += z_hi.time2_;
            t9 += z_hi.time3_;
            t10 += z_hi.time4_;

            // x += z
            TICK();
            ComputeWAXPBY(nrow, one_hi, x_hi, one_hi, z_hi, x_hi, A.isWaxpbyOptimized);
            ctrs.vecupd.add_memory_traffic<scalar_type>(3 * A.totalNumberOfRows);
            flops += (itwo * Nrow);
            TOCK(t11);
#else
            // r = Q*t
            ComputeGEMV(nrow, k - 1, one, Q, t, zero, r, A.isGemvOptimized);
            flops += (itwo * Nrow * (k - ione));
            ctrs.ortho.add_memory_traffic<scalar_type2>(A.totalNumberOfRows * (restart_length + 1));
            ctrs.ortho.add_memory_traffic<project_type>(restart_length);

            z.time1_ = z.time2_ = z.time3_ = z.time4_ = 0.0;
            TICK();
            // z = M*r
            ComputeMG(A_lo, r, z, symmetric, ctrs);
            TOCK(t5); // Preconditioner apply time
            test_data.numOfMGCalls++;
            t7 += z.time1_;
            t8 += z.time2_;
            t9 += z.time3_;
            t10 += z.time4_;

            // mixed-precision
            TICK();
            ComputeWAXPBY(nrow, one_hi, x_hi, one, z, x_hi, A.isWaxpbyOptimized);
            flops += (itwo * Nrow);
            TOCK(t11); // x += z
            ctrs.vecupd.add_memory_traffic<scalar_type>(2 * A.totalNumberOfRows);
            ctrs.vecupd.add_memory_traffic<scalar_type2>(A.totalNumberOfRows);
#endif
        } else {
            // mixed-precision x += Q*t
            ComputeGEMV(nrow, k - 1, one, Q, t, one_hi, x_hi, A.isGemvOptimized);
            flops += (itwo * Nrow * (k - ione));
            ctrs.ortho.add_memory_traffic<scalar_type2>(A.totalNumberOfRows * restart_length);
            ctrs.ortho.add_memory_traffic<scalar_type>(2 * A.totalNumberOfRows);
            ctrs.ortho.add_memory_traffic<project_type>(restart_length);
        }

        HPGMP_RANGE_POP("GMRES-IR iterations");

    } // end of outer-loop

    //const double flops_gmg = ctrs.mg_gs.get_total_flops() + ctrs.mg_rp.get_total_flops();


    // Store times
    double tt = mytimer() - t_begin;
    test_data.times[0] += tt; // Total time. All done...
    test_data.times[1] += t1 + t1_; // dot-product time
    test_data.times[2] += t2; // GEMV time in ortho
    test_data.times[3] += t6; // Ortho
    test_data.times[4] += t3; // SPMV time
    test_data.times[5] += t4; // AllReduce time
    test_data.times[6] += t5; // preconditioner apply time
    test_data.times[7] += t7; // > SpMV for GS (stays 0 for optimized code)
    test_data.times[8] += t8; // > GS
    test_data.times[9] += t9; // > Restrict for MG
    test_data.times[10] += t10; // > Prolong for MG
    test_data.times[11] += t11; // Vector update time

    test_data.times_comp[1] += t1_comp; // dot-product time
    test_data.times_comm[1] += t1_comm; // dot-product time
    test_data.times_comm[2] += t3_1; // > SPMV local copy
    test_data.times_comm[3] += t3_2; // > SPMV halo exchange
    //const double flops_tot = flops + flops_gmg + flops_spmv + flops_orth;
    // MG flops will be added later in BenchGMRES from test_data.ctrs_bench.
    const double flops_tot = flops + flops_spmv + flops_orth;
    if (verbose && A.geom->rank == 0) {
        HPGMP_fout << " > nnz(A)  : " << A.totalNumberOfNonzeros << std::endl;
        HPGMP_fout << " > nnz(MG) : " << A.totalNumberOfMGNonzeros << " (" << numSpMVs_MG << ")" << std::endl;
        HPGMP_fout << " > SpMV : " << (flops_spmv / 1000000000.0) << " / " << t3 << " = "
                   << (flops_spmv / 1000000000.0) / t3 << " Gflop/s" << std::endl;
        //HPGMP_fout << " > GMG  : " << (flops_gmg  / 1000000000.0) << " / " << t5 << " = "
        //                           << (flops_gmg  / 1000000000.0) / t5 << " Gflop/s" << std::endl;
        HPGMP_fout << " > Orth : " << (flops_orth / 1000000000.0) << " / " << t6 << " = "
                   << (flops_orth / 1000000000.0) / t6 << " Gflop/s" << std::endl;
        HPGMP_fout << " > Total: " << (flops_tot / 1000000000.0) << " / " << tt << " = "
                   << (flops_tot / 1000000000.0) / tt << " Gflop/s" << std::endl;
        HPGMP_fout << std::endl;
    }
    test_data.flops[0] += flops_tot;
    //test_data.flops[1] += flops_gmg;
    test_data.flops[2] += flops_spmv;
    test_data.flops[3] += flops_orth;

    HPGMP_RANGE_POP(__FUNCTION__);
    if (!converged) {
        HPGMP_fout << "GMRES-IR did not converge!\n";
        return 1;
    } else if (IS_NAN(normr)) {
        HPGMP_fout << "GMRES-IR resulted in NaN!\n";
        return 2;
    } else {
        return 0;
    }
}


/* --------------- *
 * specializations *
 * --------------- */

// uniform
template int GMRES_IR< SparseMatrix<double>, SparseMatrix<double>, GMRESData<double, double, double>, GMRESData<double, double, double>, Vector<double>>(
    SparseMatrix<double> const&, SparseMatrix<double> const&, GMRESData<double, double, double>&, GMRESData<double, double, double>&,
    Vector<double> const&, Vector<double>&, const int, const int, double, int&, double&, double&, bool, bool,
    TestGMRESData&);

template int GMRES_IR< SparseMatrix<float>, SparseMatrix<float>, GMRESData<float, float, float>, GMRESData<float, float, float>, Vector<float>>(
    SparseMatrix<float> const&, SparseMatrix<float> const&, GMRESData<float, float, float>&, GMRESData<float, float, float>&,
    Vector<float> const&, Vector<float>&, const int, const int, float, int&, float&, float&, bool, bool,
    TestGMRESData&);

// mixed
template int GMRES_IR< SparseMatrix<double>, SparseMatrix<float>, GMRESData<double, double, double>, GMRESData<float, float, float>, Vector<double>>(
    SparseMatrix<double> const&, SparseMatrix<float> const&, GMRESData<double, double, double>&, GMRESData<float, float, float>&,
    Vector<double> const&, Vector<double>&, const int, const int, double, int&, double&, double&, bool, bool,
    TestGMRESData&);

#ifdef HPGMP_WITH_HALF
template int GMRES_IR< SparseMatrix<double>, SparseMatrix<half, half, inner_vector_scalar_t<half>>, GMRESData<double, double, double>, GMRESData<half, inner_vector_scalar_t<half>, float>, Vector<double>>(
    SparseMatrix<double> const&, SparseMatrix<half, half, inner_vector_scalar_t<half>> const&, GMRESData<double, double, double>&, GMRESData<half, inner_vector_scalar_t<half>, float>&,
    Vector<double> const&, Vector<double>&, const int, const int, double, int&, double&, double&, bool, bool,
    TestGMRESData&);
#endif

#ifdef HPGMP_WITH_GINKGO_AMP
template int GMRES_IR< SparseMatrix<double, double>, SparseMatrix<double, float>, GMRESData<double, double, double>, GMRESData<double, float, float>, Vector<double>>(
    SparseMatrix<double, double> const&, SparseMatrix<double, float> const&, GMRESData<double, double, double>&, GMRESData<double, float, float>&,
    Vector<double> const&, Vector<double>&, const int, const int, double, int&, double&, double&, bool, bool,
    TestGMRESData&);
#endif
