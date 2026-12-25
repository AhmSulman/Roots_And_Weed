# Google Play release guide

Everything needed to put OKF on Google Play, in the order you'll need it.
Store graphics live in `assets/store/`. Regenerate the icon, splash and
feature graphic with `py -3.12 assets/make_graphics.py`.

## 0. Decide before the first upload: the package name (it can never change)

The build uses `package.domain = org.okf` + `package.name = okf`, so the app ID is
**`org.okf.okf`**. Once an app is uploaded, its app ID is permanent. If you
want something that clearly belongs to you (for example `io.github.<you>.okf`),
change `package.domain` in `buildozer.spec` **before** the first upload.

## 1. Test the debug APK on a phone

Download `okf-debug-apk` from the latest successful **Build Android APK** run
in GitHub Actions, unzip it, copy the `.apk` to the phone and open it (allow
"install unknown apps" for your file manager or browser when asked).

Checklist:

- [ ] App opens past the splash screen without crashing.
- [ ] Top bar and bottom tab bar are not hidden under the status bar or the
      gesture/navigation bar (Android 15+ draws apps edge to edge).
- [ ] **Analyze → Open audio file** asks for the "Music and audio" permission,
      then opens at internal storage, so you can browse to Music/ and Download/.
- [ ] An **MP3**, an **M4A**, and a **WAV** each analyse: BPM, key, relative
      key and confidence labels appear. `solaceAm.wav` should read A Minor.
- [ ] **Separate stems** finishes and the files appear in `Music/OKF/stems`.
- [ ] **Live → Start listening** asks for the microphone permission; the
      Level bar moves; a key appears within a few seconds of playing; it stops
      by itself at 60 s; **Analyze recording** then shows a BPM.
- [ ] Denying a permission shows a message instead of crashing.
- [ ] **Convert** turns an MP3 into a WAV in `Music/OKF/converted`, and
      **Use in Analyzer** analyses it.
- [ ] Rotating the phone or switching apps mid-analysis doesn't crash.

If something fails, a log helps: connect the phone with USB debugging and run
`adb logcat -s python` while reproducing it.

## 2. Screenshots

Play needs 2–8 phone screenshots (PNG/JPEG, 9:16 works; each side 320–3840 px).

Already rendered from the real app at phone proportions (1620×2880):

| File | Shows |
|---|---|
| `assets/store/phone_1_analyze.png` | Analysis result: 98 BPM (varies 87–100), A Minor, relative C Major |
| `assets/store/phone_2_live.png` | Live tab mid-session: A Minor at 23/60 s (demo values) |
| `assets/store/phone_3_convert.png` | Convert tab |

**Take these on the phone** (power + volume-down), because they show
things a desktop render can't:

1. **Stems done**: Analyze tab after **Separate stems**, showing the
   "Stems ready in …/Music/OKF/stems" message.
2. **Live, real session**: playing or singing, key showing, Level bar moving.
3. **Analyze with an MP3 or M4A file**: proves the format support.
4. **File picker** open on your Music folder with audio files listed.
5. *(Optional, for a 7" or 10" tablet listing)* the Analyze result on a tablet.

Before uploading, crop out the status bar if it shows personal notifications.

Other graphics (ready):

- App icon, 512×512: `assets/store/play_icon_512.png`
- Feature graphic, 1024×500: `assets/store/feature_graphic_1024x500.png`

## 3. Create the upload key (once; back it up)

Play signs the app for users ("Play App Signing"); you sign uploads with
your own **upload key**. If you lose it, Google can reset it, but that takes
days, so back it up somewhere safe that isn't this repo.

```bat
keytool -genkeypair -v -keystore okf-upload.jks -alias okf-upload ^
  -keyalg RSA -keysize 2048 -validity 10000
```

Then add four repository secrets (GitHub → Settings → Secrets and variables →
Actions):

| Secret | Value |
|---|---|
| `ANDROID_KEYSTORE_BASE64` | output of `certutil -encodehex -f okf-upload.jks okf.b64 0x40000001` (the contents of `okf.b64`), or `base64 -w0 okf-upload.jks` in Git Bash |
| `ANDROID_KEYSTORE_PASSWORD` | the keystore password |
| `ANDROID_KEY_ALIAS` | `okf-upload` |
| `ANDROID_KEY_PASSWORD` | the key password (same as the keystore password unless you chose another) |

The next **Build Android APK** run then also uploads `okf-release-aab`: the
signed `.aab` you upload to Play. Keep `*.jks` out of git (`.gitignore`
already does).

## 4. Play Console setup

1. **Developer account**: play.google.com/console, one-time US$25 fee,
   identity verification. New *personal* accounts must run a **closed test
   with at least 12 testers for 14 days** before they can publish to
   production, so start that early.
2. **Create app**: name *OKF – Octave Key Finder*, App, Free.
3. **Upload** `okf-release-aab` to *Testing → Closed testing* (or Internal
   testing first), opt in to Play App Signing.
4. Fill in the sections below, then send for review.

### Store listing

**App name** (≤30): `OKF – Octave Key Finder`

**Short description** (≤80):
`Find the key and BPM of any song, or play live and see the key in real time.`

**Full description**:

```
OKF tells you what key a piece of music is in and how fast it goes, whether it's a finished track or something you're playing right now.

ANALYZE ANY AUDIO FILE
Open MP3, M4A/AAC, WAV (including 24-bit and 32-bit float), FLAC, OGG, Opus, AIFF and more. OKF shows:
• Key, with its relative major or minor (e.g. A Minor · relative C Major), so you know both names for the same set of notes
• BPM, with a tempo curve that shows whether the tempo is steady or drifts — useful for live recordings and free-tempo playing
• A confidence label (High / Medium / Low) for both, plus the next closest key

LIVE KEY DETECTION
Tap Start listening and play or sing for up to 60 seconds. The key estimate updates as OKF hears more. The take is saved so you can analyse its tempo afterwards.

STEMS & CONVERSION
• Split a track into harmonic, percussive, instrumental and vocal-estimate stems
• Convert any supported format to WAV for your DAW

PRIVATE BY DESIGN
Everything runs on your phone. No account, no ads, no tracking, no uploads.
```

**Category**: Music & Audio. **Tags**: music tools, tuner/musician tools.
**Contact email**: required (shown publicly).
**Privacy policy URL**:
`https://github.com/AhmSulman/Roots_And_Weed/blob/main/docs/PRIVACY_POLICY.md`
(live once this is merged to `main`; fill in the contact line in it first).

### App content answers

- **Privacy policy**: URL above.
- **Ads**: No ads.
- **App access**: All functionality available without special access.
- **Content rating** (IARC questionnaire): category *Utility / Productivity /
  Other*; answer No to violence, sexuality, language, controlled substances,
  gambling, user interaction/sharing, location sharing. Expected: Everyone / PEGI 3.
- **Target audience**: 13+ (choosing under-13 brings Families policy obligations).
- **News app**: No. **Government app**: No. **Financial features**: None.
  **Health**: No.
- **Data safety**:
  - Does your app collect or share user data? **No.** Audio from the
    microphone and files is processed only on the device and never leaves
    it, which Google defines as not "collected".
  - Is data encrypted in transit? Not applicable (no transmission).
  - Account deletion: not applicable (no accounts).
- **Permissions declaration**: RECORD_AUDIO is a normal runtime permission
  and doesn't need a separate declaration form; it's explained in the
  privacy policy. No "All files access" permission is used.

### Release details

- Version: `version = 0.1.0` in `buildozer.spec`. Each upload needs a higher
  version; bump it (e.g. `0.1.1`, `0.2.0`) for every new AAB.
- Target API 36 (Android 16), min API 24 (Android 7.0), 64-bit ARM.
- Release notes for the first version:
  `First release: key and BPM detection for audio files, live key detection from the microphone, stems and WAV conversion.`
