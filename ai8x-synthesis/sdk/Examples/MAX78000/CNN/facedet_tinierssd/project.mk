# This file can be used to set build configuration
# variables.  These variables are defined in a file called
# "Makefile" that is located next to this one.

# For instructions on how to use this system, see
# https://analogdevicesinc.github.io/msdk/USERGUIDE/#build-system

# **********************************************************

# Add your config here!

BOARD = FTHR_RevA
CAMERA = OV7692

VPATH += .
VPATH += $(MAXIM_PATH)/Examples/MAX78000/CameraIF
IPATH += .
IPATH += $(MAXIM_PATH)/Examples/MAX78000/CameraIF

SRCS += post_process.c
SRCS += utils.c
