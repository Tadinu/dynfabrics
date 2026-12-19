import numpy as np
import os
import pickle
import _pickle as cPickle
import bz2
import logging

import casadi as ca
from cusadi.CusadiFunction import CusadiFunction
from dynfabrics.helpers.casadi_func_packer import (CasadiBackendType, CasadiBackendUnavailable, CasadiFastEvaluator,
                                                   CasadiNativeEvaluator, Cusadi2Evaluator,
                                                   casadi_pack_func)
from dynfabrics.helpers.variables import Variables


class InputMissmatchError(Exception):
    pass


class CasadiFunctionWrapper:
    """Evaluates a CasADi function by keyword.

    backend
        "casadi"   Plain `ca.Function` call (default; unchanged behaviour).
        "native"   The function is packed into one flat vector, constants in `fixed_inputs` are folded
                   into the graph, and the result is compiled with the C compiler and called through
                   ctypes: ~6 us instead of ~270 us per call for the panda planner. Batches are looped.
        "cusadi2"  Packed function as a cusadi2 GPU plan, evaluated for the whole batch in one launch.
        "cusadi"   CusADi batched-args function (batch_size > 1).

    fixed_inputs
        {input name: value} folded into the graph for "native"/"cusadi2". The wrapper checks at every
        call that the runtime value still equals the folded one and otherwise uses the plain CasADi call.
    backend_options
        e.g. {"dtype": np.float32} for the cusadi2 backend.
    """

    # defaults so that subclasses that skip __init__ (CasadiFunctionWrapper_deserialized) still work
    def __init__(self, name: str, variables: Variables, expressions: dict,
                 batch_size: int = 1, backend: CasadiBackendType = CasadiBackendType.CASADI, fixed_inputs: dict = None,
                 backend_options: dict = None):
        self._name = name
        self._batch_size = batch_size
        self._backend = backend
        self._fixed_inputs = {k: np.asarray(v, dtype=float) for k, v in (fixed_inputs or {}).items()}
        self._backend_options = backend_options or {}
        self._inputs = variables.as_dict()
        self._expressions = expressions
        self._argument_dictionary = variables.parameters_values()

        self._input_values = []
        self._input_keys = []
        self._expression_keys = []
        self._expression_values = []
        self._function: ca.Function = None
        self._cusadi_function: CusadiFunction = None
        self._fast_evaluator: CasadiFastEvaluator = None
        self.create_functions()

    @property
    def function(self) -> ca.Function:
        return self._function

    @property
    def is_batched(self) -> bool:
        return self._batch_size > 1

    def create_functions(self):
        for input_key, input_value in self._inputs.items():
            self._input_keys.append(input_key)
            self._input_values.append(input_value)
        for expression_key, expression_value in self._expressions.items():
            self._expression_keys.append(expression_key)
            self._expression_values.append(expression_value)
        self.print_self()
        self._function = ca.Function(self._name, self._input_values, self._expression_values, self._input_keys,
                                     self._expression_keys)
        self._input_name_set = set(self._input_keys)

        # Create backends
        if self._backend == CasadiBackendType.CUSADI:
            self.create_cusadi_func()
        elif self._backend in (CasadiBackendType.NATIVE, CasadiBackendType.CUSADI2):
            self.create_fast_evaluator()

    def create_cusadi_func(self):
        assert self.is_batched, "CusADi function is only used for batch_size > 1!"
        # Try loading batched CasADi function from disk
        try:
            from cusadi import CusadiFunction  # legacy backend, imported only when used
            self._cusadi_function = CusadiFunction(self._function, self._batch_size)
        except:
            # Save batched CasADi function to disk
            casadi_filename = f"{self._name}.casadi"
            self._function.save(casadi_filename)
            print(f"Saved batched CasADi function to {os.path.abspath(casadi_filename)} "
                  f"- Batch size: {self._batch_size}")
            assert False, (f"Failed to load batched function for {self._name}\n"
                           f"For it to be invoked(evaluated), Please compile `{casadi_filename}` to `lib{self._name}.so`\n"
                           f"by Cusadi's `run_codegen.py --fn={self._name}`\n"
                           f"Note: Make sure CMakeCache.txt is removed beforehands!")

    def create_fast_evaluator(self):
        try:
            self._func_spec = casadi_pack_func(self._function, self._fixed_inputs)
            if self._backend == CasadiBackendType.NATIVE:
                self._fast_evaluator = CasadiNativeEvaluator(self._func_spec.fn,
                                                             **{k: v for k, v in self._backend_options.items()
                                                                if k in ("march_native", "opt")})
            else:
                self._fast_evaluator = Cusadi2Evaluator(self._func_spec.fn,
                                                        dtype=self._backend_options.get("dtype", np.float64))
        except CasadiBackendUnavailable as e:
            logging.warning(f"{self._name}: backend '{self._backend.name}' unavailable, using plain CasADi. {e}")
            self._backend, self._fast_evaluator = CasadiBackendType.CASADI, None
            return
        self._pack = list(zip(self._func_spec.free_names, self._func_spec.slices))
        self._matrix_inputs = self._func_spec.matrix_inputs
        self._out_meta = []
        for k, key in enumerate(self._function.name_out()):
            sp = self._function.sparsity_out(k)
            self._out_meta.append((key, sp.is_dense(), sp.shape, sp))

    def print_self(self):
        print(f"Func Name", self._name)
        print("Input names:", self._input_keys)
        print("Input values:", self._input_values)
        print("Expression names:", self._expression_keys)
        # print("Expression values", self._expression_values)
        print("Arg dict:", self._argument_dictionary)

    def print_batched_function(self, inputs, post_evaluation: bool):
        import inspect
        import torch
        # print(inspect.signature(self._batched_function.evaluate))
        # print(inspect.getsource(type(self._batched_function).evaluate))
        # print(inspect.getsource(type(self._batched_function)._prepareInputTensor))

        assert len(inputs) == self._cusadi_function.fn_casadi.n_in()

        for i, (key, tensor) in enumerate(zip(self._input_keys, inputs)):
            print(
                f"{i}: {key:35s} "
                f"shape={tuple(tensor.shape)}, "
                f"numel={tensor.numel()}, "
                f"dtype={tensor.dtype}, "
                f"device={tensor.device}, "
                f"contiguous={tensor.is_contiguous()}"
            )
        print("num_instances:", self._cusadi_function.num_instances)
        print("n_in:", self._cusadi_function.fn_casadi.n_in())

        print(inspect.getsource(type(self._cusadi_function).__init__))
        print(inspect.getsource(type(self._cusadi_function)._setup))

        print("POST EVALUATION ---------------------------")
        if post_evaluation:
            for i, t in enumerate(inputs):
                same = bool(torch.equal(t[0], t[1]))
                print(i, self._function.name_in(i), tuple(t.shape), t.dtype, t.stride(), t.is_contiguous(),
                      "rows equal:", same)
            print(self._function(*[inputs[i][1].cpu().numpy().reshape(self._function.size_in(i), order="F")
                                   for i in range(self._function.n_in())]))  # CPU, row 1
            torch.set_printoptions(precision=12)
            print("q diff   :", (inputs[0][0] - inputs[0][1]).abs().max().item())
            print("qdot diff:", (inputs[1][0] - inputs[1][1]).abs().max().item())
            print("out diff :", (self._cusadi_function.outputs_sparse[0][0] -
                                 self._cusadi_function.outputs_sparse[0][1]).abs().max().item())

            # GPU vs CPU
            gpu = self._cusadi_function.outputs_sparse[0].cpu().numpy()
            ref = np.stack([self._function(*[inputs[i][b].cpu().numpy().reshape(self._function.size_in(i), order="F")
                                             for i in range(self._function.n_in())]).full().ravel()
                            for b in range(self._batch_size)])
            print("GPU vs CPU", np.abs(gpu - ref).max(axis=1))
        print("===========================================")

    def serialize(self, file_name):
        with bz2.BZ2File(file_name, 'w') as f:
            pickle.dump(self._function.serialize(), f)
            pickle.dump(self._argument_dictionary, f)

    def _fixed_inputs_unchanged(self) -> bool:
        d = self._argument_dictionary
        for name, val in self._fixed_inputs.items():
            if name in d and not np.array_equal(d[name], val):
                return False
        return True

    def _pack_one(self, buf: np.ndarray) -> None:
        d = self._argument_dictionary
        for name, slice in self._pack:
            try:
                v = d[name]
            except KeyError:
                raise InputMissmatchError(f"Found missing input: {name}") from None
            try:
                buf[slice] = v
            except ValueError:  # (n, 1) columns, matrices: structural nonzeros are column-major
                buf[slice] = np.ravel(np.asarray(v, dtype=float), order="F")

    def _pack_batch(self) -> np.ndarray:
        B, d, cols = self._batch_size, self._argument_dictionary, []
        for name, slice in self._pack:
            size = slice.stop - slice.start
            try:
                arr = np.asarray(d[name], dtype=float)
            except KeyError:
                raise InputMissmatchError(f"Found missing input: {name}") from None
            if name in self._matrix_inputs:
                arr = arr.ravel(order="F")[None, :] if arr.ndim == 2 else arr.transpose(0, 2, 1).reshape(arr.shape[0],
                                                                                                         -1)
            elif arr.ndim == 0:
                arr = arr.reshape(1, 1)
            elif arr.ndim == 1:
                arr = arr[None, :]  # one value shared by the whole batch
            else:
                arr = arr.reshape(arr.shape[0], -1)  # leading axis is the batch
            if arr.shape[1] != size or arr.shape[0] not in (1, B):
                raise InputMissmatchError(f"input {name}: expected {size} values per instance "
                                          f"(batch {B}), got array of shape {np.shape(d[name])}")
            cols.append(np.broadcast_to(arr, (B, size)))
        return np.concatenate(cols, axis=1)

    def _evaluate_fast(self) -> dict:
        if not self.is_batched and self._backend == CasadiBackendType.NATIVE:
            self._pack_one(self._fast_evaluator.input_buffer)
            raw = [o.copy() for o in self._fast_evaluator.eval_into_buffer()]
        else:
            raw = self._fast_evaluator.batch(self._pack_batch())
            if not self.is_batched:  # single instance on a batch backend: drop the batch axis
                raw = [r[0] for r in raw]
        out = {}
        for (key, dense, shape, sp), nz in zip(self._out_meta, raw):
            if not dense:  # rare: sparse output, expand with CasADi
                nz = [np.array(ca.DM(sp, v)) for v in (nz if self.is_batched else nz[None, :])]
                nz = np.stack(nz) if self.is_batched else nz[0]
                out[key] = nz[..., 0] if shape[1] == 1 else nz
                continue
            if shape[1] == 1:  # column vector / scalar -> 1-D
                out[key] = nz
            else:  # matrix: nonzeros are column-major
                out[key] = (nz.reshape(-1, shape[1], shape[0]).transpose(0, 2, 1) if self.is_batched
                            else nz.reshape(shape, order="F"))
        return out

    def evaluate(self, **kwargs):
        self.process_inputs(**kwargs)

        # 1- Fast evaluator (Native, Cusadi2)
        if self._fast_evaluator and self._fixed_inputs_unchanged():
            return self._evaluate_fast()

        # 2- Cusadi evaluator
        if self._cusadi_function:
            import torch
            inputs = [torch.as_tensor(kwargs[key], dtype=torch.float64, device="cuda").contiguous()
                      for key in self._input_keys]
            self._cusadi_function.evaluate(inputs)
            # self.print_batched_function(inputs, post_evaluation=True)
            return self._cusadi_function.outputs_sparse

        # 3- Casadi evaluator
        try:
            # print(self._function.generate())
            # print(len(self._function.name_in()), self._function.name_in())
            # print(len(self._function.name_out()), self._function.name_out())
            # print(self._argument_dictionary)
            output_dict = self._function(**self._argument_dictionary)
        except NotImplementedError:
            expected_inputs = list(self._inputs.keys())
            received_inputs = list(self._argument_dictionary.keys())
            unique_expected = [x for x in expected_inputs if x not in received_inputs]
            unique_received = [x for x in received_inputs if x not in expected_inputs]

            msg = "Inputs do not match\n"
            msg += f"Found unexpected inputs: {unique_received}\n"
            msg += f"Found missing inputs: {unique_expected}\n"
            raise InputMissmatchError(msg)

        # 3.1- Casadi evaluator: Post-processing `output_dict`
        for key, value in output_dict.items():
            if value.size() == (1, 1):
                output_dict[key] = np.array(value)[:, 0]
            elif value.size()[1] == 1:
                output_dict[key] = np.array(value)[:, 0]
            else:
                output_dict[key] = np.array(value)
        return output_dict

    def process_inputs(self, **kwargs):
        names = getattr(self, "_input_name_set", ())
        for key in kwargs:  # pragma no cover
            if key in names:
                self._argument_dictionary[key] = kwargs[key]
            elif key == 'x_obst' or key == 'x_obsts':
                obstacle_dictionary = {}
                for j, x_obst_j in enumerate(kwargs[key]):
                    obstacle_dictionary[f'x_obst_{j}'] = x_obst_j
                self._argument_dictionary.update(obstacle_dictionary)
            elif key == 'radius_obst' or key == 'radius_obsts':
                radius_dictionary = {}
                for j, radius_obst_j in enumerate(kwargs[key]):
                    radius_dictionary[f'radius_obst_{j}'] = radius_obst_j
                self._argument_dictionary.update(radius_dictionary)
            elif key == 'x_obst_dynamic' or key == 'x_obsts_dynamic':
                obstacle_dyn_dictionary = {}
                for j, x_obst_dyn_j in enumerate(kwargs[key]):
                    obstacle_dyn_dictionary[f'x_obst_dynamic_{j}'] = x_obst_dyn_j
                self._argument_dictionary.update(obstacle_dyn_dictionary)
            elif key == 'xdot_obst_dynamic' or key == 'xdot_obsts_dynamic':
                xdot_dyn_dictionary = {}
                for j, xdot_obst_dyn_j in enumerate(kwargs[key]):
                    xdot_dyn_dictionary[f'xdot_obst_dynamic_{j}'] = xdot_obst_dyn_j
                self._argument_dictionary.update(xdot_dyn_dictionary)
            elif key == 'xddot_obst_dynamic' or key == 'xddot_obsts_dynamic':
                xddot_dyn_dictionary = {}
                for j, xddot_obst_dyn_j in enumerate(kwargs[key]):
                    xddot_dyn_dictionary[f'xddot_obst_dynamic_{j}'] = xddot_obst_dyn_j
                self._argument_dictionary.update(xddot_dyn_dictionary)
            elif key == 'radius_obst_dynamic' or key == 'radius_obsts_dynamic':
                radius_dyn_dictionary = {}
                for j, radius_obst_dyn_j in enumerate(kwargs[key]):
                    radius_dyn_dictionary[f'radius_obst_dynamic_{j}'] = radius_obst_dyn_j
                self._argument_dictionary.update(radius_dyn_dictionary)
            elif key == 'x_obst_cuboid' or key == 'x_obsts_cuboid':
                x_obst_cuboid_dictionary = {}
                for j, x_obst_cuboid_j in enumerate(kwargs[key]):
                    x_obst_cuboid_dictionary[f'x_obst_cuboid_{j}'] = x_obst_cuboid_j
                self._argument_dictionary.update(x_obst_cuboid_dictionary)
            elif key == 'size_obst_cuboid' or key == 'size_obsts_cuboid':
                size_obst_cuboid_dictionary = {}
                for j, size_obst_cuboid_j in enumerate(kwargs[key]):
                    size_obst_cuboid_dictionary[f'size_obst_cuboid_{j}'] = size_obst_cuboid_j
                self._argument_dictionary.update(size_obst_cuboid_dictionary)
            elif key.startswith('radius_body') and key.endswith('links'):
                # Radius bodies can be passed using a dictionary where the keys are simple integers.
                radius_body_dictionary = {}
                body_size_inputs = [input_exp for input_exp in list(self._inputs.keys()) if
                                    input_exp.startswith('radius_body')]
                for link_nr, radius_body_j in kwargs[key].items():
                    try:
                        key = \
                            [body_size_input for body_size_input in body_size_inputs if
                             str(link_nr) in body_size_input][0]
                    except IndexError as e:
                        logging.warning(
                            f"No body link with index {link_nr} in the inputs. Body link {link_nr} is ignored.")
                    radius_body_dictionary[key] = radius_body_j
                self._argument_dictionary.update(radius_body_dictionary)
            else:
                self._argument_dictionary[key] = kwargs[key]


class CasadiFunctionWrapper_deserialized(CasadiFunctionWrapper):

    def __init__(self, file_name: str):
        if os.path.isfile(file_name):
            logging.info(f"Initializing CasadiFunctionWrapper from {file_name}")
            data = bz2.BZ2File(file_name, 'rb')
            self._function = ca.Function().deserialize(cPickle.load(data))
            self._argument_dictionary = cPickle.load(data)
            self._isload = True
