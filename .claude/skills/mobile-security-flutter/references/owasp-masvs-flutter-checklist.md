# OWASP MASVS v2 Verification Checklist for Flutter & Dart

## Table of Contents
1. [MASVS-STORAGE: Secure Data at Rest](#1-masvs-storage-secure-data-at-rest)
2. [MASVS-CRYPTO: Cryptography & Key Management](#2-masvs-crypto-cryptography--key-management)
3. [MASVS-AUTH: Authentication & Session Management](#3-masvs-auth-authentication--session-management)
4. [MASVS-NETWORK: Secure Network Communication](#4-masvs-network-secure-network-communication)
5. [MASVS-PLATFORM: Platform Interaction, Deep Links & WebViews](#5-masvs-platform-platform-interaction-deep-links--webviews)
6. [MASVS-CODE & MASVS-RESILIENCE: Code Quality & Defense-in-Depth](#6-masvs-code--masvs-resilience-code-quality--defense-in-depth)
7. [Secure vs. Vulnerable MASVS Implementation Patterns](#7-secure-vs-vulnerable-masvs-implementation-patterns)

---

## 1. MASVS-STORAGE: Secure Data at Rest

| Control ID | Verification Requirement | Flutter / Dart Implementation Standard | Audit Command / Check |
| :--- | :--- | :--- | :--- |
| **STORAGE-1** | Credentials, tokens, and cryptographic keys are stored in hardware-backed secure storage. | Use `flutter_secure_storage` (`encryptedSharedPreferences: true`, `KeychainAccessibility.first_unlock_this_device`). Never use `SharedPreferences` for tokens. | `rg -n "SharedPreferences|setString\(.*(token|jwt|secret|password)" lib/` |
| **STORAGE-2** | Local databases containing PII or financial data are encrypted at rest. | Use `sqlcipher_flutter_libs` with Drift/sqflite or `HiveAesCipher` with a 256-bit key stored in `flutter_secure_storage`. | `rg -n "openDatabase|Hive\.openBox" lib/` |
| **STORAGE-3** | Sensitive data is excluded from cloud/OS auto-backups. | Set `android:allowBackup="false"` and `android:fullBackupContent="false"` in `AndroidManifest.xml`; use `*this_device` keychain accessibility on iOS. | Inspect `android/app/src/main/AndroidManifest.xml` |
| **STORAGE-4** | No sensitive data is leaked via console logs, crash reports, keyboard cache, or app switcher snapshots. | Strip `print()` in release; disable `enableSuggestions` & `autocorrect` on secret `TextField`s; apply `FLAG_SECURE` / iOS privacy overlay on sensitive views. | `rg -n "\bprint\(|debugPrint\(" lib/` |

---

## 2. MASVS-CRYPTO: Cryptography & Key Management

| Control ID | Verification Requirement | Flutter / Dart Implementation Standard | Audit Command / Check |
| :--- | :--- | :--- | :--- |
| **CRYPTO-1** | Only modern authenticated encryption and hashing primitives are used. | Use `cryptography` or `pointycastle` with `AES-GCM-256`, `ChaCha20-Poly1305`, `SHA-256`/`SHA-512`, `Ed25519`. Ban `MD5`, `SHA1`, `DES`, and `AES-ECB`. | `rg -n "md5|sha1|ECB|DES" lib/` |
| **CRYPTO-2** | Random numbers, nonces, and IVs use a CSPRNG. | Always use `Random.secure()` from `dart:math`. Never use seeded `Random()` for security tokens, nonces, PKCE verifiers, or keys. | `rg -n "Random\(" lib/` |
| **CRYPTO-3** | No hardcoded symmetric keys, private keys, or static IVs in Dart source or assets. | Generate keys dynamically per device in Android Keystore / iOS Secure Enclave or derive via Argon2id/HKDF. | `rg -n "SecretKey|Uint8List\.fromList|base64Decode" lib/` |

---

## 3. MASVS-AUTH: Authentication & Session Management

| Control ID | Verification Requirement | Flutter / Dart Implementation Standard | Audit Command / Check |
| :--- | :--- | :--- | :--- |
| **AUTH-1** | OAuth2 / OIDC flows use Authorization Code + PKCE (`S256`) with verified App/Universal Links. | Never use the implicit flow or unverified custom URI schemes (`myapp://`) alone without server-bound PKCE and state validation. | Inspect OAuth client config & `AndroidManifest.xml` `<intent-filter>` |
| **AUTH-2** | Biometric authentication is cryptographically bound or paired with server-side token validation. | Configure `local_auth` with `biometricOnly: true`, `stickyAuth: true` and require hardware keystore unlock before reading the refresh token. | `rg -n "LocalAuthentication|\.authenticate\(" lib/` |
| **AUTH-3** | Logout and app reinstall cleanly wipe all local credentials and revoke server tokens. | Call backend `/auth/revoke`, execute `secureStorage.deleteAll()`, clear local encrypted DB caches, and wipe lingering iOS Keychain entries on first launch after install. | Inspect logout service & startup initializer |

---

## 4. MASVS-NETWORK: Secure Network Communication

| Control ID | Verification Requirement | Flutter / Dart Implementation Standard | Audit Command / Check |
| :--- | :--- | :--- | :--- |
| **NETWORK-1** | All traffic enforces HTTPS (TLS 1.2/1.3) with cleartext traffic disabled at the OS level. | Set `cleartextTrafficPermitted="false"` on Android and `NSAllowsArbitraryLoads = false` on iOS. | Inspect `network_security_config.xml` & `Info.plist` |
| **NETWORK-2** | Custom certificate validation never accepts arbitrary untrusted certificates in release builds. | Zero unconditional `badCertificateCallback` overrides. Any local dev override MUST assert `kDebugMode`. | `rg -n "badCertificateCallback|onHttpClientCreate" lib/` |
| **NETWORK-3** | High-sensitivity connections pin the server's SPKI SHA-256 public key hash or trusted root CA in Dart. | Configure `SecurityContext(withTrustedRoots: false)` or verify SPKI hash in Dio's `IOHttpClientAdapter` with primary + backup pins. | Inspect Dio / `HttpClient` factory |

---

## 5. MASVS-PLATFORM: Platform Interaction, Deep Links & WebViews

| Control ID | Verification Requirement | Flutter / Dart Implementation Standard | Audit Command / Check |
| :--- | :--- | :--- | :--- |
| **PLATFORM-1** | Deep links (App Links / Universal Links) validate scheme, host, path, and query parameters before routing. | Parse routes against an explicit allowlist; reject open redirects or sensitive state mutations triggered solely by deep link open. | `rg -n "getInitialLink|uriLinkStream|go_router" lib/` |
| **PLATFORM-2** | Embedded WebViews (`webview_flutter` / `flutter_inappwebview`) restrict origins, file access, and JS bridges. | Disable `allowFileAccess`, `allowUniversalAccessFromFileURLs`; restrict navigation to HTTPS allowlist; never inject auth headers into untrusted hosts. | `rg -n "WebViewController|InAppWebView|addJavaScriptChannel" lib/` |
| **PLATFORM-3** | Native MethodChannels / EventChannels validate all arguments on the Kotlin/Swift side. | Never pass raw paths or shell commands over `MethodChannel` without strict allowlist validation in `MainActivity.kt` / `AppDelegate.swift`. | `rg -n "MethodChannel|EventChannel" lib/ android/ ios/` |

---

## 6. MASVS-CODE & MASVS-RESILIENCE: Code Quality & Defense-in-Depth

| Control ID | Verification Requirement | Flutter / Dart Implementation Standard | Audit Command / Check |
| :--- | :--- | :--- | :--- |
| **CODE-1** | Dependencies are pinned in `pubspec.lock` and audited for known vulnerabilities and discontinued packages. | Run `flutter pub outdated` and `osv-scanner --lockfile=pubspec.lock` in CI. | `flutter pub outdated` |
| **RESILIENCE-1** | Release binaries strip debug symbols and enable Dart + native R8/ProGuard obfuscation. | Build with `flutter build appbundle --release --obfuscate --split-debug-info=build/symbols` and `flutter build ipa --release --obfuscate --split-debug-info=build/symbols`. | Inspect CI release workflow & `android/app/build.gradle` |
| **RESILIENCE-2** | Root/jailbreak, emulator, and hooking indicators are evaluated for high-risk financial/healthcare apps. | Combine client integrity attestation (Play Integrity API / Apple App Attest) verified on the Django backend rather than relying solely on client-side root checks. | Inspect attestation service |

---

## 7. Secure vs. Vulnerable MASVS Implementation Patterns

### 7.1 Encrypted Local Hive Box (`MASVS-STORAGE-2` & `MASVS-CRYPTO-2`)

```dart
// ❌ VULNERABLE: Opens unencrypted Hive box for sensitive user profile & offline transactions
final box = await Hive.openBox<Map>('offline_transactions');
```

```dart
// ✅ SECURE: Generates a 256-bit AES key via CSPRNG, stores it in FlutterSecureStorage, and encrypts Hive box
import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:hive_flutter/hive_flutter.dart';

Future<Box<Map>> openEncryptedTransactionsBox(FlutterSecureStorage secureStorage) async {
  const keyName = 'hive_transactions_aes256_key';
  String? encodedKey = await secureStorage.read(key: keyName);

  if (encodedKey == null) {
    final newKey = Hive.generateSecureKey(); // Uses Random.secure() 256-bit key
    encodedKey = base64UrlEncode(newKey);
    await secureStorage.write(key: keyName, value: encodedKey);
  }

  final Uint8List encryptionKey = base64Url.decode(encodedKey);
  return Hive.openBox<Map>(
    'offline_transactions',
    encryptionCipher: HiveAesCipher(encryptionKey),
  );
}
```

### 7.2 Hardened `webview_flutter` Navigation & Origin Allowlist (`MASVS-PLATFORM-2`)

```dart
// ✅ SECURE: Restricts WebView navigation to HTTPS allowlist and blocks untrusted schemes (file://, javascript:)
import 'package:webview_flutter/webview_flutter.dart';

WebViewController createHardenedWebViewController({required Set<String> allowedHosts}) {
  return WebViewController()
    ..setJavaScriptMode(JavaScriptMode.unrestricted)
    ..setNavigationDelegate(
      NavigationDelegate(
        onNavigationRequest: (NavigationRequest request) {
          final uri = Uri.tryParse(request.url);
          if (uri == null || uri.scheme != 'https' || !allowedHosts.contains(uri.host)) {
            return NavigationDecision.prevent;
          }
          return NavigationDecision.navigate;
        },
      ),
    );
}
```
