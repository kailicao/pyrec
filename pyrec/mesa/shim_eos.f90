! shim_eos.f90: MESA's eos module, called from C (Python's ctypes, or Numba's compiled code through them), for
! pyrec's MESA wrappers.
!
!   pyrec_mesa_eos_init(inlist, n, ierr)       eos_init (MESA's default cache) and a handle whose controls come from
!                                              an inlist file (inlist, n characters; MESA's &eos namelist, as MESA's
!                                              star reads it; empty: MESA's defaults); after pyrec_mesa_common_init
!   pyrec_mesa_eos_nres()                      the number of MESA's basic results (num_eos_basic_results)
!   pyrec_mesa_eos_name(i, buf, n)             the name of basic result i (1-based), blank-padded into buf (n)
!   pyrec_mesa_eos_dt(logrho, logt, xa, res, d_dlnd, d_dlnt, ierr)
!                                              eosDT_get at log10 rho, log10 T, with xa the mass fractions of
!                                              pyrec_mesa_common's eight species: the basic results and their
!                                              derivatives in ln rho and ln T (natural logarithms, as MESA's)
!   pyrec_mesa_eos_pt(logpgas, logt, xa, logrho, dlnrho_dlnpgas, dlnrho_dlnt, res, d_dlnd, d_dlnt, ierr)
!                                              eosPT_get at log10 Pgas, log10 T: the density and its derivatives,
!                                              and the same results

module pyrec_mesa_eos

   use iso_c_binding, only: c_char, c_int, c_double
   use const_def, only: dp, arg_not_provided
   use eos_def, only: num_eos_basic_results, num_eos_d_dxa_results, eosDT_result_names
   use eos_lib, only: eos_init, alloc_eos_handle_using_inlist, eosDT_get, eosPT_get
   use pyrec_mesa_common, only: n_species, chem_id, net_iso, c_string

   implicit none

   integer :: eos_handle = 0

contains

   subroutine pyrec_mesa_eos_init(inlist, n, ierr) bind(C, name='pyrec_mesa_eos_init')
      integer(c_int), value, intent(in) :: n
      character(kind=c_char), intent(in) :: inlist(n)
      integer(c_int), intent(out) :: ierr
      integer :: i_err
      ierr = 0
      if (eos_handle > 0) return
      call eos_init('', .true., i_err)
      if (i_err /= 0) then
         ierr = i_err
         return
      end if
      eos_handle = alloc_eos_handle_using_inlist(c_string(inlist, n), i_err)
      ierr = i_err
   end subroutine pyrec_mesa_eos_init

   function pyrec_mesa_eos_nres() result(nres) bind(C, name='pyrec_mesa_eos_nres')
      integer(c_int) :: nres
      nres = num_eos_basic_results
   end function pyrec_mesa_eos_nres

   subroutine pyrec_mesa_eos_name(i, buf, n) bind(C, name='pyrec_mesa_eos_name')
      integer(c_int), value, intent(in) :: i, n
      character(kind=c_char), intent(out) :: buf(n)
      integer :: k
      character(len=:), allocatable :: s
      s = trim(eosDT_result_names(i))
      buf = ' '
      do k = 1, min(n, len(s))
         buf(k) = s(k:k)
      end do
   end subroutine pyrec_mesa_eos_name

   subroutine pyrec_mesa_eos_dt(logrho, logt, xa, res, d_dlnd, d_dlnt, ierr) bind(C, name='pyrec_mesa_eos_dt')
      real(c_double), value, intent(in) :: logrho, logt
      real(c_double), intent(in) :: xa(n_species)
      real(c_double), intent(out) :: res(num_eos_basic_results), d_dlnd(num_eos_basic_results), &
         d_dlnt(num_eos_basic_results)
      integer(c_int), intent(out) :: ierr
      real(dp) :: d_dxa(num_eos_d_dxa_results, n_species), x(n_species)
      integer :: i_err
      x = xa
      call eosDT_get(eos_handle, n_species, chem_id, net_iso, x, 10.0_dp**logrho, real(logrho, dp), &
         10.0_dp**logt, real(logt, dp), res, d_dlnd, d_dlnt, d_dxa, i_err)
      ierr = i_err
   end subroutine pyrec_mesa_eos_dt

   subroutine pyrec_mesa_eos_pt(logpgas, logt, xa, logrho, dlnrho_dlnpgas, dlnrho_dlnt, res, d_dlnd, d_dlnt, &
         ierr) bind(C, name='pyrec_mesa_eos_pt')
      real(c_double), value, intent(in) :: logpgas, logt
      real(c_double), intent(in) :: xa(n_species)
      real(c_double), intent(out) :: logrho, dlnrho_dlnpgas, dlnrho_dlnt
      real(c_double), intent(out) :: res(num_eos_basic_results), d_dlnd(num_eos_basic_results), &
         d_dlnt(num_eos_basic_results)
      integer(c_int), intent(out) :: ierr
      real(dp) :: d_dxa(num_eos_d_dxa_results, n_species), x(n_species), rho, lr, a, b
      integer :: i_err
      x = xa
      call eosPT_get(eos_handle, n_species, chem_id, net_iso, x, 10.0_dp**logpgas, real(logpgas, dp), &
         10.0_dp**logt, real(logt, dp), rho, lr, a, b, res, d_dlnd, d_dlnt, d_dxa, i_err)
      logrho = lr
      dlnrho_dlnpgas = a
      dlnrho_dlnt = b
      ierr = i_err
   end subroutine pyrec_mesa_eos_pt

end module pyrec_mesa_eos
