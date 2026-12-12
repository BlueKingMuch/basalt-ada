# cmake/peer_archs.cmake - the compute capabilities the peer-tier kernels also compile for (PEER_ARCHS, PEER_ADA).
#
# A peer card (gpu-mode peer) runs only the expert tier: the expert window's decode rows, its share of a prompt chunk's
# routed experts on MMQ and the small kernels around them. The translation units of that work (basalt_peer_sources)
# additionally compile for every capability of BASALT_PEER_ARCHS, so a card of that architecture can be the peer of a
# main card of BASALT_CUDA_CC. Every other kernel stays BASALT_CUDA_CC only, and so does every other card's role.
#
#   PEER_ARCHS         compute capabilities as CMAKE_CUDA_ARCHITECTURES spells them: 86, "86;89" (sm_86 is taken too)
#   PEER_ADA           ON adds 89 (the one peer architecture of the builds before PEER_ARCHS)
#   BASALT_PEER_ARCHS  the result: sorted, once each, without BASALT_CUDA_CC (every translation unit has its code)
set(BASALT_PEER_ARCHS "")
set(_peer_archs_given ${PEER_ARCHS})
if(PEER_ADA)
  list(APPEND _peer_archs_given 89)
endif()
foreach(_a IN LISTS _peer_archs_given)
  string(STRIP "${_a}" _cc)
  string(REGEX REPLACE "^sm_" "" _cc "${_cc}")
  # the peer kernels' integer tensor-core products (mma.sync m16n8k32 s8), ldmatrix and cp.async are sm_80 instructions
  if(NOT _cc MATCHES "^[1-9][0-9]+$" OR _cc LESS 80)
    message(FATAL_ERROR "PEER_ARCHS '${PEER_ARCHS}': '${_a}' is not a compute capability of 8.0 or newer such as 86 or 89 "
                        "(the peer kernels' int8 tensor-core products, ldmatrix and cp.async need sm_80)")
  endif()
  if(NOT _cc STREQUAL BASALT_CUDA_CC)
    list(APPEND BASALT_PEER_ARCHS ${_cc})
  endif()
endforeach()
list(REMOVE_DUPLICATES BASALT_PEER_ARCHS)
list(SORT BASALT_PEER_ARCHS COMPARE NATURAL)
if(BASALT_PEER_ARCHS)
  list(TRANSFORM BASALT_PEER_ARCHS PREPEND "sm_" OUTPUT_VARIABLE _peer_arch_names)
  string(REPLACE ";" ", " _peer_arch_names "${_peer_arch_names}")
  message(STATUS "basalt: peer kernels also for ${_peer_arch_names}")
  # the start's card check reads the list (gpu_peer_archs) as BASALT_PEER_CCS=86,89, defined on that host-compiled file
  # alone: nvcc's -D would split the value at its commas
  string(REPLACE ";" "," _peer_ccs "${BASALT_PEER_ARCHS}")
  set_property(SOURCE src/program/gpu_select.cpp APPEND PROPERTY COMPILE_DEFINITIONS "BASALT_PEER_CCS=${_peer_ccs}")
endif()
# the name the builds before PEER_ARCHS defined for an sm_89 peer
if("89" IN_LIST BASALT_PEER_ARCHS)
  add_compile_definitions(BASALT_PEER_ADA=1)
endif()

# Appends every peer architecture's code to these sources' compile options. Appended: a later
# set_source_files_properties(... COMPILE_OPTIONS ...) on one of them replaces the list, so it is called after such a line.
function(basalt_peer_sources)
  foreach(_cc IN LISTS BASALT_PEER_ARCHS)
    set_property(SOURCE ${ARGN} APPEND PROPERTY COMPILE_OPTIONS "--generate-code=arch=compute_${_cc},code=sm_${_cc}")
  endforeach()
endfunction()
