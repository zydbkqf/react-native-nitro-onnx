package com.margelo.nitro.onnx.runtime.android.qnn;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.util.Log;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;

/**
 * Copies the bundled HTP skeleton (assets/qnn/libQnnHtpV*Skel.so) into files/qnn
 * before the first QNN session exists.
 *
 * The DSP opens the skeleton by filesystem path through ADSP_LIBRARY_PATH, which
 * cannot point inside the APK. Core looks for the extracted copy in the app
 * files dir and prefers it over the vendor image: a bundled libQnnHtp.so only
 * pairs with a skeleton from the same QAIRT build, while the vendor skeleton
 * belongs to whatever version the device shipped.
 */
public class QnnSkelInstaller extends ContentProvider {
  private static final String TAG = "NitroOnnxQnn";
  private static final String ASSET_DIR = "qnn";
  private static final String SKEL_SUFFIX = "Skel.so";
  private static final String TARGET_DIR = "qnn";

  @Override
  public boolean onCreate() {
    Context context = getContext();
    if (context != null) {
      installSkeletons(context);
    }
    return true;
  }

  private static void installSkeletons(Context context) {
    String[] assets;
    try {
      assets = context.getAssets().list(ASSET_DIR);
    } catch (IOException e) {
      return; // QNN was not bundled into this build.
    }
    if (assets == null || assets.length == 0) {
      return;
    }
    File targetDir = new File(context.getFilesDir(), TARGET_DIR);
    if (!targetDir.isDirectory() && !targetDir.mkdirs()) {
      Log.w(TAG, "cannot create " + targetDir);
      return;
    }
    // The bundling step rewrites the assets on every install, so the app's
    // lastUpdateTime tells whether the already extracted copies are current.
    File marker = new File(targetDir, ".installed");
    String installStamp = installStamp(context);
    if (installStamp != null && marker.isFile() && installStamp.equals(readMarker(marker))) {
      return;
    }
    for (String asset : assets) {
      if (!asset.endsWith(SKEL_SUFFIX)) {
        continue;
      }
      File target = new File(targetDir, asset);
      try {
        copy(context, ASSET_DIR + "/" + asset, target);
      } catch (IOException e) {
        Log.w(TAG, "cannot install " + asset, e);
        return;
      }
    }
    writeMarker(marker, installStamp == null ? "" : installStamp);
  }

  private static String installStamp(Context context) {
    try {
      return String.valueOf(
          context.getPackageManager().getPackageInfo(context.getPackageName(), 0).lastUpdateTime);
    } catch (Exception e) {
      return null;
    }
  }

  private static String readMarker(File marker) {
    try (InputStream input = new java.io.FileInputStream(marker)) {
      byte[] buffer = new byte[32];
      int read = input.read(buffer);
      return read <= 0 ? "" : new String(buffer, 0, read, java.nio.charset.StandardCharsets.US_ASCII);
    } catch (IOException e) {
      return null;
    }
  }

  private static void writeMarker(File marker, String stamp) {
    try (OutputStream output = new FileOutputStream(marker)) {
      output.write(stamp.getBytes(java.nio.charset.StandardCharsets.US_ASCII));
    } catch (IOException e) {
      Log.w(TAG, "cannot write " + marker, e);
    }
  }

  private static void copy(Context context, String asset, File target) throws IOException {
    File temporary = new File(target.getParentFile(), target.getName() + ".tmp");
    try (InputStream input = context.getAssets().open(asset);
        OutputStream output = new FileOutputStream(temporary)) {
      byte[] buffer = new byte[64 * 1024];
      int read;
      while ((read = input.read(buffer)) != -1) {
        output.write(buffer, 0, read);
      }
    }
    if (target.isFile() && !target.delete()) {
      throw new IOException("cannot replace " + target);
    }
    if (!temporary.renameTo(target)) {
      temporary.delete();
      throw new IOException("cannot move " + temporary + " to " + target);
    }
  }

  @Override
  public Cursor query(Uri uri, String[] projection, String selection, String[] selectionArgs,
      String sortOrder) {
    return null;
  }

  @Override
  public String getType(Uri uri) {
    return null;
  }

  @Override
  public Uri insert(Uri uri, ContentValues values) {
    return null;
  }

  @Override
  public int delete(Uri uri, String selection, String[] selectionArgs) {
    return 0;
  }

  @Override
  public int update(Uri uri, ContentValues values, String selection, String[] selectionArgs) {
    return 0;
  }
}
