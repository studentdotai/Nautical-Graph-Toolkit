---
name: mobile-security-flutter
description: >-
  Secures and audits Flutter/Dart Android and iOS apps against OWASP MASVS v2: secure
  storage, biometrics, certificate pinning, manifest and Info.plist hardening, deep links,
  obfuscation and secret leaks. Use when implementing or reviewing mobile auth, token
  storage, network security or release config. Do not use for web security (use
  web-appsec-django-angular), threat modeling (use security-threat-modeling) or CI auditing
  (use devsecops-and-code-auditing).
---

# Mobile Application Security: Flutter & Dart (`mobile-security-flutter`)

> [!IMPORTANT]
> **Critical Security Rules:**
> 1. **Never Store Secrets in Plaintext Local Storage**: Never persist access tokens, refresh tokens, PII, or encryption keys in `SharedPreferences`, unencrypted SQLite/Drift, Hive without `HiveAesCipher`, or local files. Always use `flutter_secure_storage` backed by Android Keystore (`EncryptedSharedPreferences`) and iOS Keychain (`first_unlock_this_device`).
> 2. **Never Disable TLS Certificate Validation**: Ban `badCertificateCallback = (cert, host, port) => true` and `NSAllowsArbitraryLoads = true` in production builds. Any debug proxy override MUST be gated behind `kDebugMode` and stripped from release builds.
> 3. **Bind Biometrics to Cryptographic Key Operations**: Never gate sensitive offline data or token release behind a simple boolean `if (await auth.authenticate())` check alone—attackers hook boolean return values via Frida. Bind biometric prompts to hardware Keystore/Keychain key unlocking and server-verified tokens.
> 4. **Assume the Mobile Binary Is Public**: Never ship backend admin keys, private service account credentials, or unauthenticated API endpoints in Dart code, `.env` asset files, or `google-services.json`. Dart `--obfuscate` raises reverse-engineering cost but is NOT secret storage.

## When to Use & Scope Boundaries

| Scenario | Use This Skill? | Defer To |
| :--- | :--- | :--- |
| Auditing a Flutter app against OWASP MASVS v2 (`STORAGE`, `CRYPTO`, `AUTH`, `NETWORK`, `PLATFORM`, `CODE`, `RESILIENCE`) | **Yes** | — |
| Implementing `flutter_secure_storage`, `local_auth` biometrics, or Dio/`SecurityContext` TLS SPKI pinning | **Yes** | — |
| Hardening `AndroidManifest.xml`, `Info.plist`, App Links / Universal Links, ProGuard/R8, or auditing Firebase rules | **Yes** | — |
| Hardening Django/DRF APIs or Angular web frontends | No | `web-appsec-django-angular` |
| Performing full-stack STRIDE threat modeling across mobile, web, and backend | No | `security-threat-modeling` |
| Auditing GitHub Actions CI/CD workflows or PR diffs across languages | No | `devsecops-and-code-auditing` |

---

## Core Workflow

### Phase 1: Secure Data Storage & Privacy Controls (`MASVS-STORAGE`)
1. **Configure Hardware-Backed `flutter_secure_storage`**:
   - On Android, enable `AndroidOptions(encryptedSharedPreferences: true, resetOnError: true)`.
   - On iOS, set `IOSOptions(accessibility: KeychainAccessibility.first_unlock_this_device)` so credentials are never synced to iCloud backups or migrated to a different device.
   - Wipe stale iOS Keychain entries on fresh install by checking a first-run marker in `SharedPreferences`:
   ```dart
   const secureStorage = FlutterSecureStorage(
     aOptions: AndroidOptions(encryptedSharedPreferences: true, resetOnError: true),
     iOptions: IOSOptions(accessibility: KeychainAccessibility.first_unlock_this_device),
   );
   ```
2. **Encrypt Local Structured Databases**:
   - When storing sensitive offline records in Drift/SQLite (`sqlcipher_flutter_libs`) or Hive (`HiveAesCipher`), generate a 256-bit random key via `Random.secure()` and store that key exclusively inside `flutter_secure_storage`.
3. **Prevent OS-Level Data Leakage**:
   - Enable `FLAG_SECURE` on Android (`WindowManager.LayoutParams.FLAG_SECURE`) and register an iOS `UIApplication.willResignActiveNotification` blur overlay to block app-switcher screenshots on sensitive screens.
   - Disable keyboard predictive dictionary caching on sensitive `TextField` widgets (`enableSuggestions: false, autocorrect: false, enableIMEPersonalizedLearning: false`).
   - Redact tokens and PII from `debugPrint`/`print` and crash reporting breadcrumbs (`Sentry`/`FirebaseCrashlytics`).

### Phase 2: Transport Security & TLS Certificate Pinning (`MASVS-NETWORK`)
1. **Enforce Strict Platform Transport Security**:
   - **Android (`network_security_config.xml`)**: Set `cleartextTrafficPermitted="false"` on `<base-config>`.
   - **iOS (`Info.plist`)**: Keep `NSAppTransportSecurity -> NSAllowsArbitraryLoads = false`.
2. **Implement Dart / Dio TLS Pinning with Backup Pins**:
   - Remember that **Dart's `HttpClient` uses its own BoringSSL stack and ignores Android's `network_security_config.xml` `<pin-set>`**. You must enforce SPKI or certificate SHA-256 fingerprint verification inside Dio's `IOHttpClientAdapter` (`validateCertificate`), always configuring **at least one primary pin and one backup pin** so certificate renewal never bricks installed clients:
   ```dart
   dio.httpClientAdapter = IOHttpClientAdapter(
     createHttpClient: () => HttpClient(context: SecurityContext(withTrustedRoots: true)),
     validateCertificate: (X509Certificate? cert, String host, int port) {
       if (cert == null) return false;
       final fingerprint = base64Encode(sha256.convert(cert.der).bytes);
       return allowedSha256Fingerprints.contains(fingerprint); // Primary + Backup pins
     },
   );
   ```

### Phase 3: Authentication, Biometrics & Platform Boundary Hardening (`MASVS-AUTH` & `MASVS-PLATFORM`)
1. **Choose the Right Mobile Auth & Deep Link Mechanism**:

| Feature | Vulnerable Pattern | Hardened MASVS v2 Pattern |
| :--- | :--- | :--- |
| **OAuth2 / OIDC Redirects** | Custom URI scheme (`myapp://callback`) without verification | Verified **Android App Links** (`autoVerify="true"` + `assetlinks.json`) & **iOS Universal Links** (`applinks:` + `apple-app-site-association`) + PKCE (`S256`) |
| **Biometric Unlock** | `local_auth` boolean check guarding plaintext token | Biometric-bound Keystore/Keychain access (`biometricOnly: true`, `stickyAuth: true`) + server-verified refresh token |
| **Android Components** | Implicit `<activity>` / `<receiver>` / `<provider>` with `android:exported="true"` | Explicit `android:exported="false"` on all internal components; validate incoming `Intent` URI host/scheme/path |
| **WebViews** | `javaScriptEnabled: true` + `allowFileAccessFromFileURLs: true` + untrusted URL | Restrict navigation via `NavigationDelegate` HTTPS origin allowlist; disable file access; scope JS bridges to exact origins |

2. **Validate Every Deep Link Route & Biometric Prompt**:
   ```dart
   bool isAllowedAppLink(Uri uri) {
     const allowedHosts = {'app.example.com', 'auth.example.com'};
     return uri.scheme == 'https' &&
         allowedHosts.contains(uri.host) &&
         !uri.pathSegments.contains('..');
   }

   Future<bool> verifyBiometrics(LocalAuthentication auth) async {
     if (!await auth.isDeviceSupported() || !await auth.canCheckBiometrics) return false;
     return auth.authenticate(
       localizedReason: 'Verify your identity to unlock credentials',
       options: const AuthenticationOptions(
         biometricOnly: true,
         stickyAuth: true,
         sensitiveTransaction: true,
       ),
     );
   }
   ```

### Phase 4: Release Hardening, Obfuscation & Binary/Firebase Audit (`MASVS-CODE` & `MASVS-RESILIENCE`)
1. **Build Obfuscated Release Artifacts**:
   - Build Android and iOS releases with `--obfuscate --split-debug-info=build/symbols` and enable R8/ProGuard shrinking (`minifyEnabled true`, `shrinkResources true`) in `android/app/build.gradle`:
   ```bash
   flutter build appbundle --release --obfuscate --split-debug-info=build/symbols/android
   flutter build ipa --release --obfuscate --split-debug-info=build/symbols/ios
   ```
2. **Audit APK/IPA & Firebase Configurations**:
   - Verify `android:allowBackup="false"`, `android:usesCleartextTraffic="false"`, and `android:debuggable="false"` in merged `AndroidManifest.xml`.
   - Confirm Firebase Firestore, Realtime Database, and Cloud Storage security rules enforce `request.auth != null`, custom claim `tenant_id` isolation, and `request.auth.uid == userId` rather than open read/write.

---

## Reference Library (Progressive Disclosure)

| Resource | Path | Read When... |
| :--- | :--- | :--- |
| **OWASP MASVS v2 Flutter Checklist** | [references/owasp-masvs-flutter-checklist.md](references/owasp-masvs-flutter-checklist.md) | Performing a comprehensive security audit of a Flutter codebase across all 7 MASVS v2 control groups. |
| **Secure Storage, Biometrics & TLS Pinning** | [references/secure-storage-and-tls-pinning.md](references/secure-storage-and-tls-pinning.md) | Implementing `flutter_secure_storage`, encrypted SQLite/Hive, `local_auth` biometrics, Dio TLS SPKI pinning, or screenshot/clipboard protection. |
| **Android/iOS Manifest & Firebase Audit** | [references/android-ios-manifest-and-firebase-audit.md](references/android-ios-manifest-and-firebase-audit.md) | Hardening `AndroidManifest.xml`, `Info.plist`, App/Universal Links, R8/Dart obfuscation, or auditing APK/IPA bundles and Firebase rules. |

---

## Common Gotchas & Anti-Patterns

1. **Relying Only on `network_security_config.xml` for Pinning in Flutter**: Dart's `dart:io` `HttpClient` uses its own BoringSSL stack and ignores `<pin-set>` directives in Android's `network_security_config.xml`. You MUST configure `SecurityContext` or SPKI verification in Dart/Dio.
2. **Single Leaf Certificate Pinning Without a Backup Pin**: Pinning only the current leaf certificate without an intermediate CA or backup key pin bricks every installed mobile client when the server certificate auto-renews (e.g., Let's Encrypt 90-day renewal).
3. **Shipping `.env` Assets via `pubspec.yaml`**: Bundling `.env` inside `flutter: assets:` packs the file in cleartext inside `flutter_assets/` in the APK/IPA where `unzip` + `strings` extracts it in seconds.
4. **iOS Keychain Persistence Across App Uninstall**: Unlike Android `EncryptedSharedPreferences`, iOS Keychain items persist across app uninstallation. Check a first-run flag in `SharedPreferences` on startup and call `secureStorage.deleteAll()` if the app was freshly reinstalled.
5. **Unvalidated Deep Link Parameters**: Passing deep link query parameters (`uri.queryParameters['redirect']` or `uri.pathSegments`) directly to an internal WebView or API call without host/scheme/path allowlisting enables open-redirect and token-exfiltration attacks.

---

## Verification & Completion Checklist

- [ ] Zero tokens, passwords, or PII are written to `SharedPreferences`, plaintext files, or console logs (`print`/`debugPrint`).
- [ ] `flutter_secure_storage` is configured with `encryptedSharedPreferences: true` (Android) and `KeychainAccessibility.first_unlock_this_device` (iOS), plus fresh-install keychain cleanup.
- [ ] Dart `HttpClient` / Dio enforces TLS 1.3 and certificate/SPKI pinning with at least one backup pin; zero `badCertificateCallback => true` paths exist in release builds.
- [ ] `AndroidManifest.xml` sets `android:allowBackup="false"`, explicit `android:exported="false"` on non-public components, and verified App Links (`autoVerify="true"`).
- [ ] Release builds use `flutter build appbundle/ipa --release --obfuscate --split-debug-info=...`.
