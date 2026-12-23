! shim_common.f90: what pyrec's MESA shims share: MESA's const, math, and chem modules set up once per
! process, and the species the eos and kap shims hand to MESA, with their chem ids.
!
!   pyrec_mesa_common_init(mesa_dir, n, ierr)  const_init (mesa_dir, n characters: the installation), math_init, and
!                                              chem_init('isotopes.data'), once; then the species' chem ids
!   pyrec_mesa_crad()                          MESA's radiation constant a (const_def's crad, erg cm^-3 K^-4)
!
! The species are MESA's basic net's eight (h1, he3, he4, c12, n14, o16, ne20, mg24), in that order: pyrec.mesa maps
! YREC's composition onto them.

module pyrec_mesa_common

   use iso_c_binding, only: c_char, c_int, c_double
   use const_def, only: crad
   use const_lib, only: const_init
   use math_lib, only: math_init
   use chem_lib, only: chem_init, chem_get_iso_id
   use chem_def, only: num_chem_isos

   implicit none

   integer, parameter :: n_species = 8
   character(len=4), parameter :: species_names(n_species) = &
      [character(len=4) :: 'h1', 'he3', 'he4', 'c12', 'n14', 'o16', 'ne20', 'mg24']
   integer, pointer :: chem_id(:) => null(), net_iso(:) => null()
   logical :: common_ready = .false.

contains

   ! The string of n characters from C, as a Fortran string.
   function c_string(s, n) result(f)
      integer(c_int), intent(in) :: n
      character(kind=c_char), intent(in) :: s(n)
      character(len=n) :: f
      integer :: i
      do i = 1, n
         f(i:i) = s(i)
      end do
   end function c_string

   subroutine pyrec_mesa_common_init(mesa_dir, n, ierr) bind(C, name='pyrec_mesa_common_init')
      integer(c_int), value, intent(in) :: n
      character(kind=c_char), intent(in) :: mesa_dir(n)
      integer(c_int), intent(out) :: ierr
      integer :: i_err, i
      ierr = 0
      if (common_ready) return
      call const_init(c_string(mesa_dir, n), i_err)
      if (i_err /= 0) then
         ierr = i_err
         return
      end if
      call math_init()
      call chem_init('isotopes.data', i_err)
      if (i_err /= 0) then
         ierr = i_err
         return
      end if
      allocate(chem_id(n_species), net_iso(num_chem_isos))
      net_iso = 0
      do i = 1, n_species
         chem_id(i) = chem_get_iso_id(trim(species_names(i)))
         if (chem_id(i) <= 0) then
            ierr = -i
            return
         end if
         net_iso(chem_id(i)) = i
      end do
      common_ready = .true.
   end subroutine pyrec_mesa_common_init

   function pyrec_mesa_crad() result(a) bind(C, name='pyrec_mesa_crad')
      real(c_double) :: a
      a = crad
   end function pyrec_mesa_crad

end module pyrec_mesa_common
