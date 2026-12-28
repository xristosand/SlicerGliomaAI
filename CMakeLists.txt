cmake_minimum_required(VERSION 3.16.3...3.19.7 FATAL_ERROR)

project(GliomaAI)

#-----------------------------------------------------------------------------
# Extension meta-information
set(EXTENSION_HOMEPAGE "https://github.com/xristosand/SlicerGliomaAI")

set(EXTENSION_CATEGORY "Neuroimaging")

set(EXTENSION_CONTRIBUTORS
  "Christos Andrianos (University of West Attica)"
)

set(EXTENSION_DESCRIPTION
  "GliomaAI helps researchers use brain MRI to estimate whether a glioma is low or high grade. It highlights regions that influenced the prediction."
)

set(EXTENSION_ICONURL "https://raw.githubusercontent.com/xristosand/SlicerGliomaAI/main/GliomaAI.png")

set(EXTENSION_SCREENSHOTURLS "https://raw.githubusercontent.com/xristosand/SlicerGliomaAI/main/docs/screenshots/classification.png https://raw.githubusercontent.com/xristosand/SlicerGliomaAI/main/docs/screenshots/preprocessing.png https://raw.githubusercontent.com/xristosand/SlicerGliomaAI/main/docs/screenshots/preprocessing_rslt.png https://raw.githubusercontent.com/xristosand/SlicerGliomaAI/main/docs/screenshots/results.png")

set(EXTENSION_DEPENDS "PyTorch")

#-----------------------------------------------------------------------------
# Extension dependencies
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

#-----------------------------------------------------------------------------
# Extension modules
add_subdirectory(GliomaClassifier)
## NEXT_MODULE

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
