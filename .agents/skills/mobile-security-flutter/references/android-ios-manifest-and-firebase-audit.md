# AndroidManifest.xml, Info.plist, Deep Links & Firebase Audit Reference

## Table of Contents
1. [Hardening `AndroidManifest.xml` & Network Security Config](#1-hardening-androidmanifestxml--network-security-config)
2. [Verified Android App Links & iOS Universal Links](#2-verified-android-app-links--ios-universal-links)
3. [Hardening iOS `Info.plist` & ATS Configuration](#3-hardening-ios-infoplist--ats-configuration)
4. [ProGuard / R8 & Dart Release Obfuscation](#4-proguard--r8--dart-release-obfuscation)
5. [Auditing APK / IPA Bundles & Firebase Security Rules](#5-auditing-apk--ipa-bundles--firebase-security-rules)

---

## 1. Hardening `AndroidManifest.xml` & Network Security Config

Every production Flutter Android app MUST disable ADB backup, block cleartext traffic, and explicitly set `android:exported="false"` on all internal activities, services, broadcast receivers, and content providers.

```xml
<!-- android/app/src/main/AndroidManifest.xml -->
<manifest xmlns:android="http://schemas.android.com/apk/res/android">

    <application
        android:label="SecureApp"
        android:name="${applicationName}"
        android:icon="@mipmap/ic_launcher"
        android:allowBackup="false"
        android:fullBackupContent="false"
        android:dataExtractionRules="@xml/data_extraction_rules"
        android:usesCleartextTraffic="false"
        android:networkSecurityConfig="@xml/network_security_config">

        <activity
            android:name=".MainActivity"
            android:exported="true"
            android:launchMode="singleTop"
            android:theme="@style/LaunchTheme">
            <intent-filter>
                <action android:name="android.intent.action.MAIN"/>
                <category android:name="android.intent.category.LAUNCHER"/>
            </intent-filter>

            <!-- Verified App Link (HTTPS only, autoVerify="true") -->
            <intent-filter android:autoVerify="true">
                <action android:name="android.intent.action.VIEW" />
                <category android:name="android.intent.category.DEFAULT" />
                <category android:name="android.intent.category.BROWSABLE" />
                <data android:scheme="https" android:host="auth.example.com" android:pathPrefix="/callback" />
            </intent-filter>
        </activity>

        <!-- Internal services/receivers MUST explicitly set android:exported="false" -->
        <service
            android:name=".InternalSyncService"
            android:exported="false" />
    </application>
</manifest>
```

```xml
<!-- android/app/src/main/res/xml/network_security_config.xml -->
<?xml version="1.0" encoding="utf-8"?>
<network-security-config>
    <base-config cleartextTrafficPermitted="false">
        <trust-anchors>
            <certificates src="system" />
        </trust-anchors>
    </base-config>
</network-security-config>
```

---

## 2. Verified Android App Links & iOS Universal Links

Custom URI schemes (`myapp://oauth-callback`) can be registered by any malicious app installed on the same device to hijack OAuth authorization codes. Always use domain-verified HTTPS links:

1. **Android (`https://auth.example.com/.well-known/assetlinks.json`)**:
   Host the SHA-256 signing certificate fingerprint of your release keystore and set `android:autoVerify="true"` on the `<intent-filter>`.
2. **iOS (`https://auth.example.com/.well-known/apple-app-site-association`)**:
   Configure `Associated Domains` (`applinks:auth.example.com`) in Xcode Capabilities and restrict allowed paths to `/callback/*`.
3. **Dart Deep Link Input Validation**:
   ```dart
   bool isTrustedDeepLink(Uri uri) {
     return uri.scheme == 'https' &&
         uri.host == 'auth.example.com' &&
         uri.path == '/callback' &&
         !uri.path.contains('..');
   }
   ```

---

## 3. Hardening iOS `Info.plist` & ATS Configuration

Ensure `ios/Runner/Info.plist` enforces App Transport Security (ATS) and declares minimal hardware permission usage descriptions:

```xml
<!-- ios/Runner/Info.plist -->
<key>NSAppTransportSecurity</key>
<dict>
    <key>NSAllowsArbitraryLoads</key>
    <false/>
    <key>NSAllowsArbitraryLoadsInWebContent</key>
    <false/>
</dict>
<key>NSFaceIDUsageDescription</key>
<string>Authenticate with Face ID to unlock your encrypted credentials.</string>
```

---

## 4. ProGuard / R8 & Dart Release Obfuscation

Enable native code shrinking in `android/app/build.gradle` and Dart symbol obfuscation in release builds:

```groovy
// android/app/build.gradle
android {
    buildTypes {
        release {
            signingConfig signingConfigs.release
            minifyEnabled true
            shrinkResources true
            proguardFiles getDefaultProguardFile('proguard-android-optimize.txt'), 'proguard-rules.pro'
        }
    }
}
```

```bash
# Build obfuscated Android App Bundle & iOS IPA (archive debug symbols separately in secure CI storage)
flutter build appbundle --release --obfuscate --split-debug-info=build/symbols/android
flutter build ipa --release --obfuscate --split-debug-info=build/symbols/ios
```

---

## 5. Auditing APK / IPA Bundles & Firebase Security Rules

### 5.1 Pre-Release Binary Secret & Manifest Audit
Run these commands against built artifacts to verify no `.env` files, private keys, or debug flags were packaged:

```bash
# 1. Inspect packaged assets and search for leaked keys/endpoints inside an APK
unzip -l build/app/outputs/bundle/release/app-release.aab | rg -i "\.env|\.pem|\.key|secret|private"
strings -n 8 build/app/intermediates/merged_native_libs/release/out/lib/arm64-v8a/libapp.so | rg -i "AIza|sk_live_|eyJhbGci|BEGIN PRIVATE KEY"
```

### 5.2 Auditing Firebase `google-services.json` & Security Rules
`google-services.json` and `GoogleService-Info.plist` contain the Firebase Web API key (`AIza...`) and project ID, which are public identifiers. Because attackers extract these from every APK/IPA, **Firestore, Realtime Database, and Cloud Storage rules MUST enforce strict tenant and UID authorization**:

```javascript
// ❌ VULNERABLE: Allows any authenticated user (or public user) to read/write all documents
rules_version = '2';
service cloud.firestore {
  match /databases/{database}/documents {
    match /{document=**} {
      allow read, write: if request.auth != null;
    }
  }
}
```

```javascript
// ✅ SECURE: Enforces strict UID ownership, tenant isolation via custom claims, and schema validation
rules_version = '2';
service cloud.firestore {
  match /databases/{database}/documents {
    match /tenants/{tenantId}/profiles/{userId} {
      allow read: if request.auth != null
                  && request.auth.token.tenant_id == tenantId
                  && request.auth.uid == userId;
      allow update: if request.auth != null
                    && request.auth.token.tenant_id == tenantId
                    && request.auth.uid == userId
                    && !request.resource.data.diff(resource.data).affectedKeys().hasAny(['role', 'tenant_id', 'is_verified']);
    }
  }
}
```
