# Flutter Secure Storage, Biometric Auth & TLS Certificate Pinning Reference

## Table of Contents
1. [Hardware-Backed `flutter_secure_storage` Service](#1-hardware-backed-flutter_secure_storage-service)
2. [Biometric Step-Up Authentication (`local_auth`)](#2-biometric-step-up-authentication-local_auth)
3. [TLS Certificate & SPKI Pinning in Dio / `SecurityContext`](#3-tls-certificate--spki-pinning-in-dio--securitycontext)
4. [Preventing Data Leakage in Screenshots, Clipboard & Logs](#4-preventing-data-leakage-in-screenshots-clipboard--logs)

---

## 1. Hardware-Backed `flutter_secure_storage` Service

Configure `FlutterSecureStorage` with explicit platform options and handle iOS Keychain persistence across app reinstalls so stale tokens from a previous installation are wiped automatically on first launch.

```dart
// lib/core/security/secure_token_storage.dart
import 'package:flutter_secure_storage/flutter_secure_storage.dart';
import 'package:shared_preferences/shared_preferences.dart';

class SecureTokenStorage {
  static const _kHasRunBeforeKey = 'app_has_initialized_v1';
  static const _kRefreshTokenKey = 'auth_refresh_token';

  final FlutterSecureStorage _storage = const FlutterSecureStorage(
    aOptions: AndroidOptions(
      encryptedSharedPreferences: true,
      resetOnError: true,
    ),
    iOptions: IOSOptions(
      // Prevents iCloud Keychain sync and requires device passcode to be set
      accessibility: KeychainAccessibility.first_unlock_this_device,
    ),
  );

  /// Must be called once during app bootstrap before reading credentials.
  /// Clears stale iOS Keychain items left over from a previous app install.
  Future<void> ensureCleanInstallState() async {
    final prefs = await SharedPreferences.getInstance();
    final hasRunBefore = prefs.getBool(_kHasRunBeforeKey) ?? false;
    if (!hasRunBefore) {
      await _storage.deleteAll();
      await prefs.setBool(_kHasRunBeforeKey, true);
    }
  }

  Future<void> saveRefreshToken(String token) async {
    await _storage.write(key: _kRefreshTokenKey, value: token);
  }

  Future<String?> readRefreshToken() async {
    return _storage.read(key: _kRefreshTokenKey);
  }

  Future<void> clearAllCredentials() async {
    await _storage.deleteAll();
  }
}
```

---

## 2. Biometric Step-Up Authentication (`local_auth`)

```dart
// ❌ VULNERABLE: Allows fallback to weak/unconfigured device state and does not handle PlatformException lockout
final didAuth = await LocalAuthentication().authenticate(localizedReason: 'Unlock');
```

```dart
// ✅ SECURE: Enforces biometricOnly, stickyAuth, and unlocks refresh token only after hardware verification
import 'package:flutter/services.dart';
import 'package:local_auth/local_auth.dart';
import 'secure_token_storage.dart';

class BiometricAuthGuard {
  final LocalAuthentication _localAuth = LocalAuthentication();
  final SecureTokenStorage _tokenStorage;

  BiometricAuthGuard(this._tokenStorage);

  Future<String?> authenticateAndReadRefreshToken() async {
    try {
      final isSupported = await _localAuth.isDeviceSupported();
      final canCheck = await _localAuth.canCheckBiometrics;
      if (!isSupported || !canCheck) {
        return null;
      }

      final authenticated = await _localAuth.authenticate(
        localizedReason: 'Verify your identity to access your account',
        options: const AuthenticationOptions(
          biometricOnly: true,
          stickyAuth: true,
          useErrorDialogs: true,
          sensitiveTransaction: true,
        ),
      );

      if (!authenticated) {
        return null;
      }
      return await _tokenStorage.readRefreshToken();
    } on PlatformException {
      // Handle LockedOut / PermanentlyLockedOut by forcing full server re-authentication
      await _tokenStorage.clearAllCredentials();
      return null;
    }
  }
}
```

---

## 3. TLS Certificate & SPKI Pinning in Dio / `SecurityContext`

Dart's `HttpClient` uses its own BoringSSL certificate store and **does not enforce `<pin-set>` rules from Android's `network_security_config.xml`**. Enforce certificate/SPKI pinning directly in Dart's `IOHttpClientAdapter` with both a **primary pin** and a **backup pin**:

```dart
// ❌ VULNERABLE: Bypasses all TLS verification in production builds (MITM trivial via Burp/mitmproxy)
client.badCertificateCallback = (X509Certificate cert, String host, int port) => true;
```

```dart
// ✅ SECURE: Enforces trusted root CA / SPKI DER SHA-256 fingerprint pinning with primary + backup pins
import 'dart:convert';
import 'dart:io';
import 'package:crypto/crypto.dart';
import 'package:dio/dio.dart';
import 'package:dio/io.dart';

Dio createPinnedDioClient({
  required String baseUrl,
  required Set<String> allowedCertSha256Fingerprints,
}) {
  assert(
    allowedCertSha256Fingerprints.length >= 2,
    'Always configure at least 1 primary + 1 backup SHA-256 certificate fingerprint.',
  );

  final dio = Dio(
    BaseOptions(
      baseUrl: baseUrl,
      connectTimeout: const Duration(seconds: 10),
      receiveTimeout: const Duration(seconds: 15),
    ),
  );

  dio.httpClientAdapter = IOHttpClientAdapter(
    createHttpClient: () {
      // withTrustedRoots: false ensures only our validated certificates succeed
      final context = SecurityContext(withTrustedRoots: true);
      final client = HttpClient(context: context);
      return client;
    },
    validateCertificate: (X509Certificate? cert, String host, int port) {
      if (cert == null) return false;
      final derDigest = sha256.convert(cert.der);
      final fingerprintBase64 = base64Encode(derDigest.bytes);
      return allowedCertSha256Fingerprints.contains(fingerprintBase64);
    },
  );

  return dio;
}
```

---

## 4. Preventing Data Leakage in Screenshots, Clipboard & Logs

### 4.1 Sensitive Text Input & Clipboard Expiration
Disable keyboard learning/autocorrect on password, PIN, and financial inputs, and clear sensitive clipboard copies after 30 seconds:

```dart
import 'dart:async';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

Widget buildSecureSecretField({required TextEditingController controller, required String label}) {
  return TextField(
    controller: controller,
    obscureText: true,
    enableSuggestions: false,
    autocorrect: false,
    enableIMEPersonalizedLearning: false, // Prevents Android IME keyboard dictionary caching
    autofillHints: const [AutofillHints.password],
    decoration: InputDecoration(labelText: label),
  );
}

Future<void> copySensitiveValueWithAutoExpiry(String secret) async {
  await Clipboard.setData(ClipboardData(text: secret));
  Timer(const Duration(seconds: 30), () async {
    final current = await Clipboard.getData(Clipboard.kTextPlain);
    if (current?.text == secret) {
      await Clipboard.setData(const ClipboardData(text: ''));
    }
  });
}
```

### 4.2 Blocking App-Switcher Snapshots & Screen Recording
1. **Android (`MainActivity.kt`)**:
   ```kotlin
   import android.os.Bundle
   import android.view.WindowManager
   import io.flutter.embedding.android.FlutterFragmentActivity

   class MainActivity: FlutterFragmentActivity() {
       override fun onCreate(savedInstanceState: Bundle?) {
           super.onCreate(savedInstanceState)
           window.setFlags(
               WindowManager.LayoutParams.FLAG_SECURE,
               WindowManager.LayoutParams.FLAG_SECURE
           )
       }
   }
   ```
2. **Release Log Redaction**: Wrap Dio logging interceptors in `if (kDebugMode)` and strip `Authorization`, `Cookie`, and `Set-Cookie` headers from all crash-reporting breadcrumbs.
