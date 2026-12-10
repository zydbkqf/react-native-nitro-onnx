package com.margelo.nitro.onnx.runtime.android.qnn;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.util.Log;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * Mirrors the bundled HTP skeletons (assets/qnn/libQnnHtpV*Skel.so) into files/qnn
 * before the first QNN session exists.
 *
 * The DSP opens the skeleton by filesystem path through ADSP_LIBRARY_PATH, which
 * cannot point inside the APK. Core looks for the extracted copy in the app
 * files dir and prefers it over the vendor image: a bundled libQnnHtp.so only
 * pairs with a skeleton from the same QAIRT build, while the vendor skeleton
 * belongs to whatever version the device shipped.
 *
 * files/qnn has to mirror the APK exactly. Core only asks whether the directory
 * holds a libQnnHtpV*Skel.so, so a leftover from an older QNN_HTP_VERSIONS (or from
 * a QNN build the user has since upgraded away from) would keep being treated as
 * app-bundled. The extraction therefore lands in a staging directory and replaces
 * the old one atomically, and a build without assets/qnn clears the directory.
 */
public class QnnSkelInstaller extends ContentProvider {
  private static final String TAG = "NitroOnnxQnn";
  private static final String ASSET_DIR = "qnn";
  private static final String SKEL_SUFFIX = "Skel.so";
  private static final String TARGET_DIR = "qnn";
  private static final String MARKER = ".installed";
  private static final String TEMPORARY_DIR = TARGET_DIR + ".new";
  private static final String RETIRED_DIR = TARGET_DIR + ".old";

  @Override
  public boolean onCreate() {
    Context context = getContext();
    if (context != null) {
      installSkeletons(context);
    }
    return true;
  }

  private static void installSkeletons(Context context) {
    File targetDir = new File(context.getFilesDir(), TARGET_DIR);
    List<String> skeletons = bundledSkeletons(context);
    if (skeletons.isEmpty()) {
      // A build without assets/qnn must not leave an older bundle behind: core
      // only checks that files/qnn holds a libQnnHtpV*Skel.so, so a stale copy
      // would keep being treated as app-bundled and paired with the plain
      // libonnxruntime.so.
      clearSkeletons(targetDir);
      return;
    }

    File marker = new File(targetDir, MARKER);
    String installStamp = installStamp(context);
    if (installStamp != null && isCurrent(targetDir, skeletons, marker, installStamp)) {
      return;
    }
    replaceSkeletons(context, targetDir, skeletons, installStamp);
  }

  private static List<String> bundledSkeletons(Context context) {
    List<String> skeletons = new ArrayList<>();
    String[] assets;
    try {
      assets = context.getAssets().list(ASSET_DIR);
    } catch (IOException e) {
      return skeletons; // QNN was not bundled into this build.
    }
    if (assets == null) {
      return skeletons;
    }
    for (String asset : assets) {
      if (asset.endsWith(SKEL_SUFFIX)) {
        skeletons.add(asset);
      }
    }
    return skeletons;
  }

  // The bundling step rewrites the assets on every install, so the app's
  // lastUpdateTime tells whether the already extracted copies are current. The
  // file list is compared too: a marker alone cannot prove the directory still
  // matches, and leftovers from an older QNN_HTP_VERSIONS have to disappear.
  private static boolean isCurrent(File targetDir, List<String> skeletons, File marker, String stamp) {
    if (!targetDir.isDirectory() || !stamp.equals(readMarker(marker))) {
      return false;
    }
    File[] files = targetDir.listFiles();
    if (files == null) {
      return false;
    }
    int matches = 0;
    for (File file : files) {
      String name = file.getName();
      if (name.equals(MARKER)) {
        continue;
      }
      if (!file.isFile() || !skeletons.contains(name)) {
        return false;
      }
      matches++;
    }
    return matches == skeletons.size();
  }

  // Extract into a fresh directory and swap it in, so a failure halfway leaves
  // the previous bundle intact instead of a directory with a partial set of Skel.
  private static void replaceSkeletons(Context context, File targetDir, List<String> skeletons,
      String installStamp) {
    File stagingDir = new File(context.getFilesDir(), TEMPORARY_DIR);
    File retiredDir = new File(context.getFilesDir(), RETIRED_DIR);
    deleteRecursively(stagingDir);
    deleteRecursively(retiredDir);
    if (!stagingDir.isDirectory() && !stagingDir.mkdirs()) {
      Log.w(TAG, "cannot create " + stagingDir);
      return;
    }
    for (String asset : skeletons) {
      try {
        copy(context, ASSET_DIR + "/" + asset, new File(stagingDir, asset));
      } catch (IOException e) {
        Log.w(TAG, "cannot install " + asset, e);
        deleteRecursively(stagingDir);
        return;
      }
    }
    if (!writeMarker(new File(stagingDir, MARKER), installStamp == null ? "" : installStamp)) {
      deleteRecursively(stagingDir);
      return;
    }
    if (targetDir.exists() && !targetDir.renameTo(retiredDir)) {
      Log.w(TAG, "cannot retire " + targetDir);
      deleteRecursively(stagingDir);
      return;
    }
    if (!stagingDir.renameTo(targetDir)) {
      Log.w(TAG, "cannot move " + stagingDir + " to " + targetDir);
      if (retiredDir.isDirectory()) {
        retiredDir.renameTo(targetDir);
      }
      deleteRecursively(stagingDir);
      return;
    }
    deleteRecursively(retiredDir);
  }

  // Non-QNN builds (and a failed extraction) leave the app without a current
  // bundle: drop every Skel and the marker, but keep unrelated files.
  private static void clearSkeletons(File targetDir) {
    if (!targetDir.isDirectory()) {
      return;
    }
    File[] files = targetDir.listFiles();
    if (files != null) {
      for (File file : files) {
        String name = file.getName();
        if (!name.equals(MARKER) && !name.endsWith(SKEL_SUFFIX) && !name.endsWith(".tmp")) {
          continue;
        }
        if (!file.delete()) {
          Log.w(TAG, "cannot delete stale " + file);
        }
      }
    }
    String[] remaining = targetDir.list();
    if (remaining != null && remaining.length == 0 && !targetDir.delete()) {
      Log.w(TAG, "cannot delete empty " + targetDir);
    }
  }

  private static void deleteRecursively(File file) {
    if (!file.exists()) {
      return;
    }
    if (file.isDirectory()) {
      File[] children = file.listFiles();
      if (children != null) {
        for (File child : children) {
          deleteRecursively(child);
        }
      }
    }
    if (!file.delete()) {
      Log.w(TAG, "cannot delete " + file);
    }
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
    try (InputStream input = new FileInputStream(marker)) {
      byte[] buffer = new byte[32];
      int read = input.read(buffer);
      return read <= 0 ? "" : new String(buffer, 0, read, StandardCharsets.US_ASCII);
    } catch (IOException e) {
      return null;
    }
  }

  private static boolean writeMarker(File marker, String stamp) {
    try (OutputStream output = new FileOutputStream(marker)) {
      output.write(stamp.getBytes(StandardCharsets.US_ASCII));
      return true;
    } catch (IOException e) {
      Log.w(TAG, "cannot write " + marker, e);
      return false;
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
