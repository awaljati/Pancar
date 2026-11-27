rtl_tcp - RTL-SDR server used by Pancar
=======================================

Pancar starts x64/rtl_tcp.exe in the background when the input
"RTL-SDR (USB)" is selected. These files are unmodified binaries from the
RTL-SDR Blog build of the rtl-sdr tools (supports the RTL-SDR Blog V4 / R828D):

  Source code : https://github.com/rtlsdrblog/rtl-sdr-blog
  Releases    : https://github.com/rtlsdrblog/rtl-sdr-blog/releases

Files
  rtl_tcp.exe     IQ server that Pancar connects to
  rtl_test.exe    check that the dongle works:   rtl_test -t
  rtl_biast.exe   switch the bias-tee:           rtl_biast -b 1   (0 = off)
  rtlsdr.dll, pthreadVC2.dll, msvcr100.dll   libraries needed by the above

Licence
  The rtl-sdr tools are licensed under the GNU General Public License,
  version 2 or later (GPL-2.0-or-later). Full text:
  https://www.gnu.org/licenses/old-licenses/gpl-2.0.txt
  They run as separate programs; Pancar talks to rtl_tcp only over a local
  TCP socket and contains none of their code.
  When distributing Pancar with these files, include the GPL text (as
  COPYING.txt in this folder) and the source link above.

Driver
  Windows needs the WinUSB driver for the dongle (install once with Zadig,
  https://zadig.akeo.ie). If the dongle already works in SDR#, it is installed.
