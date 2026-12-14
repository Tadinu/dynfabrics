import torch
import numpy as np
import os
import pickle
import _pickle as cPickle
import bz2
import logging

import casadi as ca
from cusadi import CusadiFunction
from dynfabrics.helpers.variables import Variables


class InputMissmatchError(Exception):
    pass


class CasadiFunctionWrapper:
    def __init__(self, name: str, variables: Variables, expressions: dict,
                 batch_size: int = 1):
        self._name = name
        self._batch_size = batch_size
        self._inputs = variables.asDict()
        self._expressions = expressions
        self._argument_dictionary = variables.parameters_values()

        self._input_values = []
        self._input_keys = []
        self._expression_keys = []
        self._expression_values = []
        self._function: ca.Function = None
        self._batched_function = None
        self.create_functions()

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
        self.create_batched_func()

    def function(self) -> ca.Function:
        return self._function

    def create_batched_func(self):
        if self._batch_size > 1:
            # Try loading batched CasADi function from disk
            try:
                self._batched_function = CusadiFunction(self._function, self._batch_size)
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

    @property
    def is_batched(self) -> bool:
        return self._batch_size > 1

    def print_self(self):
        print(f"Func Name", self._name)
        print("Input names:", self._input_keys)
        print("Input values:", self._input_values)
        print("Expression names:", self._expression_keys)
        # print("Expression values", self._expression_values)
        print("Arg dict:", self._argument_dictionary)

    def print_batched_function(self, inputs, post_evaluation: bool):
        import inspect
        # print(inspect.signature(self._batched_function.evaluate))
        # print(inspect.getsource(type(self._batched_function).evaluate))
        # print(inspect.getsource(type(self._batched_function)._prepareInputTensor))

        assert len(inputs) == self._batched_function.fn_casadi.n_in()

        for i, (key, tensor) in enumerate(zip(self._input_keys, inputs)):
            print(
                f"{i}: {key:35s} "
                f"shape={tuple(tensor.shape)}, "
                f"numel={tensor.numel()}, "
                f"dtype={tensor.dtype}, "
                f"device={tensor.device}, "
                f"contiguous={tensor.is_contiguous()}"
            )
        print("num_instances:", self._batched_function.num_instances)
        print("n_in:", self._batched_function.fn_casadi.n_in())

        print(inspect.getsource(type(self._batched_function).__init__))
        print(inspect.getsource(type(self._batched_function)._setup))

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
            print("out diff :", (self._batched_function.outputs_sparse[0][0] -
                                 self._batched_function.outputs_sparse[0][1]).abs().max().item())

            # GPU vs CPU
            gpu = self._batched_function.outputs_sparse[0].cpu().numpy()
            ref = np.stack([self._function(*[inputs[i][b].cpu().numpy().reshape(self._function.size_in(i), order="F")
                                             for i in range(self._function.n_in())]).full().ravel()
                            for b in range(self._batch_size)])
            print("GPU vs CPU", np.abs(gpu - ref).max(axis=1))
        print("===========================================")

    def serialize(self, file_name):
        with bz2.BZ2File(file_name, 'w') as f:
            pickle.dump(self._function.serialize(), f)
            pickle.dump(self._argument_dictionary, f)

    def evaluate(self, **kwargs):
        self.process_inputs(**kwargs)

        # Run Cusadi
        if self._batched_function:
            inputs = [torch.as_tensor(kwargs[key], dtype=torch.float64, device="cuda").contiguous()
                      for key in self._input_keys]
            self._batched_function.evaluate(inputs)
            # self.print_batched_function(inputs, post_evaluation=True)
            return self._batched_function.outputs_sparse

        # Run Casadi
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
        for key, value in output_dict.items():
            if value.size() == (1, 1):
                output_dict[key] = np.array(value)[:, 0]
            elif value.size()[1] == 1:
                output_dict[key] = np.array(value)[:, 0]
            else:
                output_dict[key] = np.array(value)
        return output_dict

    def process_inputs(self, **kwargs):
        for key in kwargs:  # pragma no cover
            if key == 'x_obst' or key == 'x_obsts':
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
            logging.info(f"Initializing casadiFunctionWrapper from {file_name}")
            data = bz2.BZ2File(file_name, 'rb')
            self._function = ca.Function().deserialize(cPickle.load(data))
            self._argument_dictionary = cPickle.load(data)
            self._isload = True
