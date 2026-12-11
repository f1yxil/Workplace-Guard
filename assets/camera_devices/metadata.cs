using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
[ComImport, Guid("29840822-5B84-11D0-BD3B-00A0C911CE86"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface ICreateDevEnum { [PreserveSig] int CreateClassEnumerator([In] ref Guid category, out IEnumMoniker result, int flags); }
[ComImport, Guid("55272A00-42CB-11CE-8135-00AA004BB851"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IPropertyBag { [PreserveSig] int Read([MarshalAs(UnmanagedType.LPWStr)] string name, [MarshalAs(UnmanagedType.Struct)] out object value, IntPtr error); [PreserveSig] int Write([MarshalAs(UnmanagedType.LPWStr)] string name, ref object value); }
public class CameraMetadata {
 public string Name; public string Path; public int Index;
 public static CameraMetadata[] Get() {
  object root = null; IEnumMoniker iterator = null;
  var items = new List<CameraMetadata>();
  try {
   root = Activator.CreateInstance(Type.GetTypeFromCLSID(new Guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86")));
   Guid category = new Guid("860BB310-5D01-11D0-BD3B-00A0C911CE86");
   if (((ICreateDevEnum)root).CreateClassEnumerator(ref category, out iterator, 0) != 0 || iterator == null) return items.ToArray();
   IMoniker[] next = new IMoniker[1]; int index = 0;
   while (index < 32 && iterator.Next(1, next, IntPtr.Zero) == 0) {
    object storage = null;
    try {
     Guid bagId = new Guid("55272A00-42CB-11CE-8135-00AA004BB851");
     next[0].BindToStorage(null, null, ref bagId, out storage);
     object name, path; var bag = (IPropertyBag)storage;
     bag.Read("FriendlyName", out name, IntPtr.Zero); bag.Read("DevicePath", out path, IntPtr.Zero);
     items.Add(new CameraMetadata { Index = index, Name = Convert.ToString(name), Path = Convert.ToString(path) });
    } finally { if (storage != null) Marshal.ReleaseComObject(storage); Marshal.ReleaseComObject(next[0]); }
    index++;
   }
   return items.ToArray();
  } finally { if (iterator != null) Marshal.ReleaseComObject(iterator); if (root != null) Marshal.ReleaseComObject(root); }
 }
}
// Enumerating IMFActivate metadata does not activate an IMFMediaSource: the
// physical camera is never opened here. See MFEnumDeviceSources documentation.
public class MediaFoundationMetadata {
 [DllImport("mfplat.dll", ExactSpelling=true)] static extern int MFStartup(int version, int flags);
 [DllImport("mfplat.dll", ExactSpelling=true)] static extern int MFShutdown();
 [DllImport("mfplat.dll", ExactSpelling=true)] static extern int MFCreateAttributes(out IntPtr attributes, int count);
 [DllImport("mf.dll", ExactSpelling=true)] static extern int MFEnumDeviceSources(IntPtr attributes, out IntPtr devices, out int count);
 [UnmanagedFunctionPointer(CallingConvention.StdCall)] delegate int SetGuid(IntPtr self, ref Guid key, ref Guid value);
 [UnmanagedFunctionPointer(CallingConvention.StdCall)] delegate int GetString(IntPtr self, ref Guid key, out IntPtr text, out int length);
 static T Method<T>(IntPtr pointer, int slot) where T : class {
  IntPtr table = Marshal.ReadIntPtr(pointer);
  return (T)(object)Marshal.GetDelegateForFunctionPointer(Marshal.ReadIntPtr(table, slot * IntPtr.Size), typeof(T));
 }
 static string StringAttribute(IntPtr pointer, Guid key) {
  IntPtr text = IntPtr.Zero; int length;
  try {
   if (Method<GetString>(pointer, 13)(pointer, ref key, out text, out length) < 0 || text == IntPtr.Zero) return "";
   return Marshal.PtrToStringUni(text, length);
  } finally { if (text != IntPtr.Zero) Marshal.FreeCoTaskMem(text); }
 }
 public static CameraMetadata[] Get() {
  IntPtr attributes = IntPtr.Zero, array = IntPtr.Zero; int count = 0;
  var items = new List<CameraMetadata>(); bool started = false;
  try {
   Marshal.ThrowExceptionForHR(MFStartup(0x20070, 1)); started = true;
   Marshal.ThrowExceptionForHR(MFCreateAttributes(out attributes, 1));
   Guid sourceType = new Guid("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3");
   Guid videoType = new Guid("8ac3587a-4ae7-42d8-99e0-0a6013eef90f");
   Marshal.ThrowExceptionForHR(Method<SetGuid>(attributes, 24)(attributes, ref sourceType, ref videoType));
   Marshal.ThrowExceptionForHR(MFEnumDeviceSources(attributes, out array, out count));
   for (int index = 0; index < Math.Min(count, 32); index++) {
    IntPtr activation = Marshal.ReadIntPtr(array, index * IntPtr.Size);
    items.Add(new CameraMetadata { Index = index,
     Name = StringAttribute(activation, new Guid("60d0e559-52f8-4fa2-bbce-acdb34a8ec01")),
     Path = StringAttribute(activation, new Guid("58f0aad8-22bf-4f8a-bb3d-d2c4978c6e2f")) });
   }
   return items.ToArray();
  } finally {
   if (array != IntPtr.Zero) {
    for (int index = 0; index < count; index++) {
     IntPtr activation = Marshal.ReadIntPtr(array, index * IntPtr.Size);
     if (activation != IntPtr.Zero) Marshal.Release(activation);
    }
    Marshal.FreeCoTaskMem(array);
   }
   if (attributes != IntPtr.Zero) Marshal.Release(attributes);
   if (started) MFShutdown();
  }
 }
}

// This program enumerates device metadata only. It never activates a source,
// creates a VideoCapture, starts a stream, or reads image data.
public class CameraMetadataProgram {
 public static int Main() {
  Console.OutputEncoding = new System.Text.UTF8Encoding(false);
  CameraMetadata[] directShow = new CameraMetadata[0];
  CameraMetadata[] mediaFoundation = new CameraMetadata[0];
  try { directShow = CameraMetadata.Get(); } catch { }
  try { mediaFoundation = MediaFoundationMetadata.Get(); } catch { }
  var serializer = new System.Web.Script.Serialization.JavaScriptSerializer();
  Console.WriteLine(serializer.Serialize(new { DirectShow=directShow, MediaFoundation=mediaFoundation }));
  return 0;
 }
}
