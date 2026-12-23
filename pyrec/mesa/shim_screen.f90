! shim_screen.f90: MESA's screening of a reaction's rate, called from C (and so from Python's ctypes and Numba), for
! pyrec's MESA wrappers.
!
! One bind(C) routine with plain arguments, around MESA's rates_lib:
!   pyrec_mesa_screen(temp, den, abar, zbar, z2bar, n, z1, a1, z2, a2, mode, ln_f, dln_f_dlnt, dln_f_dlnd, ierr)
!       the screening factor f of n reactions (charges z1, z2 and masses a1, a2 of the two nuclei) at one point
!       (temp in K, den in g cm^-3, and the composition's mean mass number abar, mean charge zbar, and mean squared
!       charge z2bar over the ions), by MESA's screening_mode `mode` (0: Chugunov et al. 2007, MESA's default; 1:
!       the extended Graboske/Alastuey-Jancovici screening; 2: Salpeter's weak screening), as ln f and its
!       logarithmic derivatives in T and in density.
! Needs pyrec_mesa_common_init (shim_common.f90: math_init sets the charges' precomputed powers that the Chugunov
! screening reads). Built into libpyrec_mesa.so by build.sh, against the installation's libraries.

module pyrec_mesa_screening

   use iso_c_binding, only: c_int, c_double
   use const_def, only: dp
   use rates_def, only: Screen_Info, chugunov_screening, extended_screening, salpeter_screening
   use rates_lib, only: screen_set_context, screen_pair, screen_init_AZ_info

   implicit none

   private
   public :: pyrec_mesa_screen

contains

   subroutine pyrec_mesa_screen(temp, den, abar, zbar, z2bar, n, z1, a1, z2, a2, mode, ln_f, dln_f_dlnt, &
                                dln_f_dlnd, ierr) bind(C, name='pyrec_mesa_screen')
      real(c_double), value, intent(in) :: temp, den, abar, zbar, z2bar
      integer(c_int), value, intent(in) :: n, mode
      real(c_double), intent(in) :: z1(n), a1(n), z2(n), a2(n)
      real(c_double), intent(out) :: ln_f(n), dln_f_dlnt(n), dln_f_dlnd(n)
      integer(c_int), intent(out) :: ierr
      type(Screen_Info) :: sc
      real(dp) :: y(1), z158(1), scor, scordt, scordd
      real(dp) :: zs13, zhat, zhat2, lzav, aznut, zs13inv
      integer :: k, screening_mode, i_err
      ! MESA's mode for each of pyrec's: Chugunov (MESA's default), extended, Salpeter.
      select case (mode)
      case (0)
         screening_mode = chugunov_screening
      case (1)
         screening_mode = extended_screening
      case (2)
         screening_mode = salpeter_screening
      case default
         ierr = -1
         return
      end select
      ierr = 0
      ! The species' list is empty: it sets only the mean Z^1.58, which none of the three modes reads.
      y = 0.0_dp
      z158 = 0.0_dp
      call screen_set_context(sc, temp, den, log10(temp), log10(den), zbar, abar, z2bar, screening_mode, 0, y, z158)
      do k = 1, n
         zs13 = 0.0_dp; zhat = 0.0_dp; zhat2 = 0.0_dp; lzav = 0.0_dp; aznut = 0.0_dp; zs13inv = 0.0_dp
         if (screening_mode == extended_screening) then
            i_err = 0
            call screen_init_AZ_info(a1(k), z1(k), a2(k), z2(k), zs13, zhat, zhat2, lzav, aznut, zs13inv, i_err)
            if (i_err /= 0) then
               ierr = i_err
               return
            end if
         end if
         ! low_logT_lim -100: no temperature below which the factor is set to 0.
         call screen_pair(sc, a1(k), z1(k), a2(k), z2(k), screening_mode, zs13, zhat, zhat2, lzav, aznut, zs13inv, &
                          -100.0_dp, scor, scordt, scordd, i_err)
         if (i_err /= 0 .or. scor <= 0.0_dp) then
            ierr = merge(i_err, -2, i_err /= 0)
            return
         end if
         ln_f(k) = log(scor)
         dln_f_dlnt(k) = scordt * temp / scor
         dln_f_dlnd(k) = scordd * den / scor
      end do
   end subroutine pyrec_mesa_screen

end module pyrec_mesa_screening
