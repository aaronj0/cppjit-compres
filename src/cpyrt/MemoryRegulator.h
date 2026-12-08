#ifndef CPYRT_MEMORYREGULATOR_H
#define CPYRT_MEMORYREGULATOR_H

#include "Python.h"
#include "cppjit_interop.h"

namespace cppjit::cpyrt {

class CPPInstance;

class MemoryRegulator {
public:
  MemoryRegulator();

  // called when a new python proxy object is created
  static bool RegisterPyObject(CPPInstance* pyobj,
                               interop::TCppObject_t cppobj);

  // called when a the python proxy object is about to be garbage collected or
  // when it is about to delete the proxied C++ object, if owned
  static bool UnregisterPyObject(CPPInstance* pyobj, PyObject* pyclass);

  // new reference to python object matching cppobj, or 0 on failure
  static PyObject* RetrievePyObject(interop::TCppObject_t cppobj,
                                    PyObject* pyclass);
};

} // namespace cppjit::cpyrt

#endif // !CPYRT_MEMORYREGULATOR_H
