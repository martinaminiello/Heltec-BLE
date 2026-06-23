Import("env")
import os

# Aggiungiamo i percorsi di inclusione corretti per risolvere "flatbuffers/flatbuffers.h"
# che viene cercato dai file di esp-tflite-micro
libdeps_dir = env.subst("$PROJECT_LIBDEPS_DIR")
pioenv = env.subst("$PIOENV")

fb_path = os.path.join(libdeps_dir, pioenv, "flatbuffers", "include")
env.Append(CPPPATH=[fb_path])