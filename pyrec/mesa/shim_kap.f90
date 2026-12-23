! shim_kap.f90: MESA's kap module, called from C (Python's ctypes, or Numba's compiled code through them), for
! pyrec's MESA wrappers.
!
!   pyrec_mesa_kap_init(inlist, n, ierr)       kap_init (MESA's default cache) and a handle whose controls come from
!                                              an inlist file (inlist, n characters; MESA's &kap namelist: the tables'
!                                              prefixes, Zbase, Type 2; empty: MESA's defaults), its tables and hooks
!                                              set up as MESA's star sets them up; after pyrec_mesa_eos_init
!   pyrec_mesa_kap_get(logrho, logt, xa, kap, dlnkap_dlnrho, dlnkap_dlnt, ierr)
!                                              kap_get at log10 rho, log10 T, with xa the mass fractions of
!                                              pyrec_mesa_common's eight species; the free electrons and the
!                                              degeneracy kap_get takes, with their derivatives, from MESA's eos at
!                                              the same point, as MESA's star takes them

module pyrec_mesa_kap

   use iso_c_binding, only: c_char, c_int, c_double
   use const_def, only: dp
   use eos_def, only: num_eos_basic_results, i_lnfree_e, i_eta
   use kap_def, only: num_kap_fracs
   use kap_lib, only: kap_init, alloc_kap_handle_using_inlist, kap_get
   use pyrec_mesa_common, only: n_species, chem_id, net_iso, c_string
   use pyrec_mesa_eos, only: pyrec_mesa_eos_dt

   implicit none

   integer :: kap_handle = 0

contains

   subroutine pyrec_mesa_kap_init(inlist, n, ierr) bind(C, name='pyrec_mesa_kap_init')
      integer(c_int), value, intent(in) :: n
      character(kind=c_char), intent(in) :: inlist(n)
      integer(c_int), intent(out) :: ierr
      integer :: i_err
      ierr = 0
      if (kap_handle > 0) return
      call kap_init(.true., '', i_err)
      if (i_err /= 0) then
         ierr = i_err
         return
      end if
      ! The handle's tables and hooks are set up by alloc_kap_handle_using_inlist itself (kap_lib.f90: it calls
      ! kap_setup_tables and kap_setup_hooks); a second kap_setup_tables would read an AESOPUS file again, which
      ! MESA refuses (its tables are allocated once).
      kap_handle = alloc_kap_handle_using_inlist(c_string(inlist, n), i_err)
      ierr = i_err
   end subroutine pyrec_mesa_kap_init

   subroutine pyrec_mesa_kap_get(logrho, logt, xa, kap, dlnkap_dlnrho, dlnkap_dlnt, ierr) &
         bind(C, name='pyrec_mesa_kap_get')
      real(c_double), value, intent(in) :: logrho, logt
      real(c_double), intent(in) :: xa(n_species)
      real(c_double), intent(out) :: kap, dlnkap_dlnrho, dlnkap_dlnt
      integer(c_int), intent(out) :: ierr
      real(c_double) :: res(num_eos_basic_results), d_dlnd(num_eos_basic_results), d_dlnt(num_eos_basic_results)
      real(dp) :: x(n_species), fracs(num_kap_fracs), dxa(n_species), k, kr, kt
      integer(c_int) :: e_err
      integer :: i_err
      call pyrec_mesa_eos_dt(logrho, logt, xa, res, d_dlnd, d_dlnt, e_err)
      if (e_err /= 0) then
         ierr = e_err
         return
      end if
      x = xa
      call kap_get(kap_handle, n_species, chem_id, net_iso, x, real(logrho, dp), real(logt, dp), &
         res(i_lnfree_e), d_dlnd(i_lnfree_e), d_dlnt(i_lnfree_e), res(i_eta), d_dlnd(i_eta), d_dlnt(i_eta), &
         fracs, k, kr, kt, dxa, i_err)
      kap = k
      dlnkap_dlnrho = kr
      dlnkap_dlnt = kt
      ierr = i_err
   end subroutine pyrec_mesa_kap_get

end module pyrec_mesa_kap
