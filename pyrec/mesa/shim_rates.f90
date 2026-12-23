! shim_rates.f90: MESA's rates module, called from C (and so from Python's ctypes), for pyrec's MESA wrappers.
!
! Three bind(C) routines with plain arguments, around MESA's rates_lib:
!   pyrec_mesa_rates_init(ierr)               MESA's rates initialized as MESA's star does with its star_job
!                                             defaults (reactions.list, the default JINA REACLIB, rate_tables, no
!                                             Suzuki or special weak rates, the default cache); after
!                                             pyrec_mesa_common_init (shim_common.f90);
!   pyrec_mesa_rates_id(name, n)              a reaction's id in MESA (0 when MESA has no such reaction);
!   pyrec_mesa_rates_raw(ir, nt, logt, out, ierr)
!                                             the reaction's raw rate at nt temperatures (log10 T): MESA's unscreened
!                                             rate, N_A <sigma v> for a two-body reaction (cm^3 mol^-1 s^-1).
! Built into libpyrec_mesa.so by build.sh, against the installation's libraries.

module pyrec_mesa_rates

   use iso_c_binding, only: c_char, c_int, c_double
   use const_def, only: dp
   use rates_def, only: T_Factors
   use rates_lib, only: rates_init, rates_reaction_id, eval_tfactors, get_raw_rate
   use pyrec_mesa_common, only: c_string

   implicit none

   private
   public :: pyrec_mesa_rates_init, pyrec_mesa_rates_id, pyrec_mesa_rates_raw

contains

   subroutine pyrec_mesa_rates_init(ierr) bind(C, name='pyrec_mesa_rates_init')
      integer(c_int), intent(out) :: ierr
      integer :: i_err
      logical, save :: ready = .false.
      ierr = 0
      if (ready) return
      call rates_init('reactions.list', '', 'rate_tables', .false., .false., '', '', '', i_err)
      ierr = i_err
      ready = (i_err == 0)
   end subroutine pyrec_mesa_rates_init

   function pyrec_mesa_rates_id(name, n) result(ir) bind(C, name='pyrec_mesa_rates_id')
      integer(c_int), value, intent(in) :: n
      character(kind=c_char), intent(in) :: name(n)
      integer(c_int) :: ir
      ir = rates_reaction_id(c_string(name, n))
   end function pyrec_mesa_rates_id

   subroutine pyrec_mesa_rates_raw(ir, nt, logt, out, ierr) bind(C, name='pyrec_mesa_rates_raw')
      integer(c_int), value, intent(in) :: ir, nt
      real(c_double), intent(in) :: logt(nt)
      real(c_double), intent(out) :: out(nt)
      integer(c_int), intent(out) :: ierr
      type(T_Factors), target :: tf_rec
      type(T_Factors), pointer :: tf
      real(dp) :: temp, raw
      integer :: k, i_err
      tf => tf_rec
      ierr = 0
      do k = 1, nt
         temp = 10.0_dp**logt(k)
         call eval_tfactors(tf, real(logt(k), dp), temp)
         call get_raw_rate(ir, temp, tf, raw, i_err)
         if (i_err /= 0) then
            ierr = i_err
            return
         end if
         out(k) = raw
      end do
   end subroutine pyrec_mesa_rates_raw

end module pyrec_mesa_rates
