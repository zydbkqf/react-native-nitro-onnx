# Third-party licenses for `packages/vision`

Every library under `thirdparty/` keeps its upstream license files in place.
This directory carries an unmodified copy of the texts that must travel with
any binary distribution, so a release build can be audited without reading the
whole source tree.

| Library | Version | License | Files here |
| --- | --- | --- | --- |
| libjpeg-turbo | 3.2.1 | IJG + Modified BSD (3-clause) | `libjpeg-turbo/LICENSE.md`, `libjpeg-turbo/README.ijg` |
| libpng | 1.6.59 | libpng-2.0 | `libpng/LICENSE` |
| libwebp | 1.6.0 | BSD (3-clause) + PATENTS grant | `libwebp/COPYING`, `libwebp/PATENTS` |
| react-native-nitro-modules | `>=0.35.8` | MIT, Copyright (c) Marc Rousavy | `react-native-nitro-modules-MIT.txt` |

## Scope

Only JPEG, PNG and WebP are vendored. All three are permissive: the only
obligation is that the attribution notice ships with the application.

HEIC is deliberately absent. HEVC decoding has no permissively licensed
implementation — libheif/libde265 are LGPL-3.0, and static linking them into a
React Native framework would require shipping object files so recipients can
relink. HEIC therefore goes through the platform decoders (iOS ImageIO,
Android `ImageDecoder` on API 28+), which carry no such obligation. That also
keeps HEIC pixels OS-dependent, which is acceptable because HEIC is not part of
the golden-image acceptance tests.
