from pprint import pprint
import transformers
import pdb
import copy

from .editable_model import EditableModel

import torch
import os

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"


def resolve_attribute_chain(root_obj, attr_chain):
    """Resolves a chain of attributes (or indices) from a root object.

    The attr_chain is a string of attributes (or indices) separated by dots.
    If an element in the chain represents a digit and the current object is indexable,
    it will be treated as an index.
    """
    current_obj = root_obj
    for attr in attr_chain.split("."):
        # If the attribute is a digit and current_obj supports indexing,
        # assume it's an index.
        if attr.isdigit():
            # Convert to integer index and use indexing
            current_obj = current_obj[int(attr)]
        else:
            try:
                # Try to get the attribute.
                current_obj = getattr(current_obj, attr)
            except AttributeError:
                # Alternatively, if current_obj is a dict, try using it as a key.
                current_obj = current_obj[attr]
    return current_obj


def parent_module(model, pname):
    components = pname.split(".")
    parent = model

    for component in components[:-1]:
        if hasattr(parent, component):
            parent = getattr(parent, component)
        elif component.isdigit():
            parent = parent[int(component)]
        else:
            raise RuntimeError(f"Couldn't find child module {component}")

    if not hasattr(parent, components[-1]):
        raise RuntimeError(f"Couldn't find child module {components[-1]}")

    return parent


def brackets_to_periods(name):
    return name.replace("[", ".").replace("]", "")

def euc(query, key):
    # Euclidean distance
    if len(key.shape) < 2:
        key = key.view(1, -1)
    return torch.cdist(key, query, p=2)


def perturb_values(chosen_value, num_pert, device):
    # Create a bunch of noised versions of the value, then create batch, then train value
    chosen_value = chosen_value
    noise = torch.normal(0, 1, chosen_value.shape, device=device)
    noise[0] = noise[0] * 0
    noise.requires_grad = True
    chosen_value = chosen_value + noise
    return chosen_value

#region


# class GRACE(EditableModel):
#     def __init__(self, model, config, model_constructor):
#         super().__init__(model, config, model_constructor)
#         self.config = config
#         self.log_dict = {}
#         self.model = model
#         self.config = config
#         # self.tokenizer = model.tokenizer
#         layer = config.inner_params[0]

#         if not str(self.config.device).startswith("cuda"):
#             self.config.device = f"cuda:{self.config.device}"

#         self.device = self.config.device
#         self.original_layer = None

#         # --- ensure proper formatting (GRACE edits ~layers~ not weights matrices) ---
#         suffixes = [".weight", ".bias"]
#         self.layer = (
#             layer.rsplit(".", 1)[0]
#             if any(layer.endswith(x) for x in suffixes)
#             else layer
#         )

#         # for n, p in self.model.named_parameters():
#         #     p.requires_grad = False

#         # if isinstance(
#         #     self.model, transformers.models.gpt2.modeling_gpt2.GPT2LMHeadModel
#         # ):
#         #     transpose = False
#         # else:
#         #     transpose = True
#         transpose = False

#         if "momu" in self.config.model_name.lower():
#             transpose = True

#         # --- Add GRACE to chosen layers ---
#         edit_module = parent_module(self.model, brackets_to_periods(self.layer))
#         layer_name = self.layer.rsplit(".", 1)[-1]
#         original_layer = getattr(edit_module, layer_name)
#         if type(original_layer) is not GRACEAdapter:
#             setattr(
#                 edit_module,
#                 layer_name,
#                 GRACEAdapter(config, original_layer, transpose=transpose).to(
#                     self.device
#                 ),
#             )
#             self.original_layer = copy.deepcopy(original_layer)

#     def __call__(self, **kwargs):
#         # if self.config.task == "hallucination":
#         #     print(kwargs)
#         #     key_id = (kwargs["labels"] == -100).sum() - 1
#         #     setattr(eval(f"self.model.{self.layer}"), "key_id", key_id) # Tell GRACE which token to use for its query (default is the last token)
#         return self.model(**kwargs)

#     def reset_layer(self):
#         layer_name = self.layer.rsplit(".", 1)[-1]
#         edit_module = parent_module(self.model, brackets_to_periods(self.layer))
#         setattr(edit_module, layer_name, self.original_layer.to(self.device))

#     def generate(self, *args, **kwargs):
#         setattr(eval(f"self.model.{self.layer}"), "key_id", -1)
#         return self.model.generate(*args, **kwargs)

#     def decode_ids(self, mol, num_beams, max_length):
#         return self.model.decode_ids(mol, num_beams, max_length)

#     def rolllback(self, edit_id):
#         layer = eval(f"self.model.{self.layer}")
#         layer.delete_key(edit_id)

#     def edit(self, tokens, edit_id):
#         key_id = (tokens["text"]["input_ids"].clone() == -100).sum() - 1
#         # setattr(eval(f"self.model.{self.layer}"), "key_id", key_id)
#         setattr(resolve_attribute_chain(self.model, self.layer), "key_id", key_id)

#         # --- pass edit label, training mode, and key_id into GRACE ---
#         setattr(
#             resolve_attribute_chain(self.model, self.layer),
#             "edit_label",
#             tokens["text"]["input_ids"].clone(),
#         )
#         setattr(resolve_attribute_chain(self.model, self.layer), "training", True)
#         setattr(resolve_attribute_chain(self.model, self.layer), "edit_id", edit_id)

#         # setattr(eval(f"self.model.{self.layer}"), "training", True)
#         # setattr(eval(f"self.model.{self.layer}"), "edit_label", tokens["input_ids"].clone())
#         # setattr(eval(f"self.model.{self.layer}"), "edit_id", edit_id)

#         self.losses = []
#         # --- train GRACE value ---
#         for i in range(self.config.n_iter):
#             # --- insert iteration into each layer (only initiate keys on iteration 1) ---
#             # setattr(eval(f"self.model.{self.layer}"), "iter", i)
#             setattr(resolve_attribute_chain(self.model, self.layer), "iter", i)

#             # --- pass tokens through model (including through the GRACE layer) ---
#             # outputs = self.model(**tokens)
#             outputs = self.model(tokens)
#             if i == 0:
#                 # --- we only need to create an optimizer for the first iteration (but forward pass instantiates the key, so optimzer is passed after first inference) ---
#                 optimizer = torch.optim.Adam(
#                     self.model.parameters(), self.config.edit_lr
#                 )
#             loss = outputs.loss
#             loss.backward()
#             optimizer.step()
#             optimizer.zero_grad()
#             self.losses.append(loss.detach().cpu().numpy())

#         self.loss = loss  # Log final loss

#         # --- pull out info we want to log from the GRACE layer ---
#         # setattr(eval(f"self.model.{self.layer}"), "training", False)
#         setattr(resolve_attribute_chain(self.model, self.layer), "training", False)
#         # chosen_key = getattr(eval(f"self.model.{self.layer}"), "chosen_key")
#         chosen_key = getattr(
#             resolve_attribute_chain(self.model, self.layer), "chosen_key"
#         )
#         # nkeys = len(getattr(eval(f"self.model.{self.layer}"), "keys"))
#         nkeys = len(getattr(resolve_attribute_chain(self.model, self.layer), "keys"))

#         self.log_dict["chosen_key"] = chosen_key
#         self.log_dict["nkeys"] = nkeys


# class GRACEAdapter(torch.nn.Module):
#     def __init__(self, config, layer, transpose):
#         super(GRACEAdapter, self).__init__()

#         self.layer = layer
#         self.weight = self.layer.weight
#         self.init_epsilon = config.eps
#         self.dist_fn = config.dist_fn
#         self.replacement = config.replacement
#         self.device = layer.weight.device
#         self.config = config
#         self.num_pert = config.num_pert
#         self.key_id = -1
#         self.ensure_replace_token_loc = False

#         if transpose:
#             self.key_shape = layer.weight.shape[1]
#             self.value_shape = layer.weight.shape[0]
#         else:
#             self.key_shape = layer.weight.shape[0]
#             self.value_shape = layer.weight.shape[1]
#         self.training = False

#     def add_key(self, new_key, new_value, new_edit_id):
#         keys = torch.vstack(
#             [self.keys, new_key.detach()]
#         )  # Add new key to list of keys
#         values = torch.nn.Parameter(
#             torch.vstack([self.values, new_value]), requires_grad=True
#         )  # Add new value to list of values
#         new_epsilon = torch.tensor(self.init_epsilon, device=self.device).view(1)
#         if self.epsilons.nelement() == 0:
#             epsilons = new_epsilon
#         else:
#             epsilons = torch.vstack(
#                 [self.epsilons, new_epsilon]
#             )  # Add new epsilon to list of epsilons
#         key_labels = [
#             self.edit_label
#         ] + self.key_labels  # Add new key_label to list of key_labels

#         edit_ids = [self.edit_ids] + [new_edit_id]
#         return keys, values, epsilons, key_labels, edit_ids

#     def delete_key(self, edit_id):
#         if "keys" not in self.__dict__ or self.edit_ids == []:
#             print("no keys")
#             return
#         if edit_id in self.edit_ids:
#             index_to_remove = self.edit_ids.index(edit_id)
#             self.keys = torch.cat(
#                 (self.keys[:index_to_remove], self.keys[index_to_remove + 1 :]), dim=0
#             )
#             self.values = torch.nn.Parameter(
#                 torch.cat(
#                     (self.values[:index_to_remove], self.values[index_to_remove + 1 :]),
#                     dim=0,
#                 ),
#                 requires_grad=True,
#             )
#             self.epsilons = torch.cat(
#                 (self.epsilons[:index_to_remove], self.epsilons[index_to_remove + 1 :]),
#                 dim=0,
#             )
#             self.key_labels = (
#                 self.key_labels[:index_to_remove]
#                 + self.key_labels[index_to_remove + 1 :]
#             )
#             self.edit_ids = (
#                 self.edit_ids[:index_to_remove] + self.edit_ids[index_to_remove + 1 :]
#             )
#             print(
#                 self.keys.shape,
#                 self.values.shape,
#                 self.epsilons.shape,
#                 len(self.key_labels),
#                 len(self.edit_ids),
#             )
#         else:
#             print("not found")

#     def init_key_value(self, query, value):
#         key = query.detach()
#         epsilon = torch.tensor(
#             self.init_epsilon, device=self.device, requires_grad=False
#         ).view(1)
#         key_label = [self.edit_label]
#         edit_ids = [self.edit_id]
#         return key, value, epsilon, key_label, edit_ids

#     def label_match(self, edit_label, key_label):
#         return edit_label.float().mean() == key_label.float().mean()

#     def split_epsilons_in_half(self, nearest_key, smallest_distance):
#         self.epsilons[nearest_key] = (
#             smallest_distance / 2
#         ) - 1e-5  # Cut nearest epsilon in half
#         self.epsilons[-1] = smallest_distance / 2  # Cut new epsilon in half

#     def forward(self, *args):
#         # Run layer forward and save what it would have returned for this instance
#         layer_out = self.layer(*args)

#         ### If training, we need to modify the codebook
#         if (not self.training) & ("keys" not in self.__dict__):
#             # If it's not training time and we haven't added any keys yet (this is before doing any editing)
#             # print(self.__dict__)
#             return layer_out
#         else:
#             if not self.training:
#                 if self.key_id == -1:
#                     token_to_edit = args[0].shape[1] - 1
#                     self.key_id = args[0].shape[1] - 1
#                 else:
#                     token_to_edit = min(self.key_id, args[0].shape[1] - 1)
#             else:
#                 token_to_edit = min(
#                     self.key_id, args[0].shape[1] - 1
#                 )  # args[0].shape[1] - 1 is sequence length
#             query = args[0][:, token_to_edit, :]  # Just use activation for last token
#             if self.config.val_init == "cold":
#                 new_value = torch.nn.Parameter(
#                     torch.rand(
#                         1, self.value_shape, requires_grad=True, device=self.device
#                     )
#                 )
#             elif self.config.val_init == "warm":
#                 new_value = torch.nn.Parameter(
#                     layer_out[:, token_to_edit, :].detach(), requires_grad=True
#                 )

#             if "keys" not in self.__dict__ or self.keys.nelement() == 0:
#                 # If no keys exist, initialize keys, values, epsilons, and key labels
#                 (
#                     self.keys,
#                     self.values,
#                     self.epsilons,
#                     self.key_labels,
#                     self.edit_ids,
#                 ) = self.init_key_value(query, new_value)
#             elif self.iter == 0:
#                 # Keys exist, so we have decide whether or not to update them (the fact that we've made it to this point means there was an error!)

#                 # --- search through keys for a match for query ---
#                 dists = torch.cdist(self.keys, query, p=2).view(-1, len(query))
#                 smallest_distance, nearest_key = dists.min(0)

#                 if smallest_distance > (self.init_epsilon + self.epsilons[nearest_key]):
#                     # If there's no close key, make a new key
#                     (
#                         self.keys,
#                         self.values,
#                         self.epsilons,
#                         self.key_labels,
#                         self.edit_ids,
#                     ) = self.add_key(query, new_value, self.edit_id)
#                 else:
#                     # If there is a close key, we need to handle conflicts
#                     if not self.label_match(
#                         self.edit_label, self.key_labels[nearest_key]
#                     ):
#                         (
#                             self.keys,
#                             self.values,
#                             self.epsilons,
#                             self.key_labels,
#                             self.edit_ids,
#                         ) = self.add_key(query, new_value, self.edit_id)
#                         self.split_epsilons_in_half(nearest_key, smallest_distance)
#                     else:
#                         # If the current label is the SAME as the nearest label, just make the nearest epsilon bigger
#                         if smallest_distance > self.epsilons[nearest_key]:
#                             if self.config.eps_expand == "coverage":
#                                 self.epsilons[nearest_key] = (
#                                     smallest_distance  # Replace nearest epsilon with dist between old key and new key
#                                 )
#                             elif self.config.eps_expand == "moving_average":
#                                 a = 0.5
#                                 self.keys[nearest_key] = (
#                                     a * self.keys[nearest_key] + (1 - a) * query
#                                 )  # Move old key to be halfway between
#                                 self.epsilons[nearest_key] = smallest_distance
#                                 # self.epsilons[nearest_key] = smallest_distance + self.init_epsilon
#             else:
#                 # If not iter 0, we don't need to change keys, we just need to learn the value
#                 pass
#         # print(token_to_edit)
#         # compute distance from query to all keys and find the closest keys

#         dists = torch.cdist(self.keys, query, p=2).view(-1, len(query))
#         if dists.nelement() == 0:
#             return layer_out
#         smallest_dist, self.chosen_key = dists.min(0)
#         smallest_dist = smallest_dist.view(-1, 1)
#         chosen_value = self.values[self.chosen_key]
#         eps = self.epsilons[self.chosen_key].view(-1, 1)

#         if (self.config.val_train == "adv") and (self.training):
#             chosen_value = perturb_values(chosen_value, self.num_pert, self.device)

#         if self.replacement == "replace_all":
#             layer_out = torch.where(
#                 (smallest_dist <= eps).view(-1, 1, 1),
#                 chosen_value.unsqueeze(1).repeat_interleave(layer_out.shape[1], 1),
#                 layer_out,
#             )
#         elif self.replacement == "replace_last":
#             layer_out[:, token_to_edit] = torch.where(
#                 (smallest_dist <= eps), chosen_value, layer_out[:, token_to_edit]
#             )
#         elif self.replacement == "replace_prompt":
#             layer_out[:, :token_to_edit] = torch.where(
#                 (smallest_dist <= eps), chosen_value, layer_out[:, :token_to_edit]
#             )
#         else:
#             print("token replacement choice not found")
#         return layer_out
#endregion

import torch
import copy
import transformers

# class GRACE(EditableModel):
#     def __init__(self, model, config, model_constructor):
#         super().__init__(model, config, model_constructor)
#         self.config = config
#         self.log_dict = {}
#         self.model = model
#         self.config = config
#         layer = config.inner_params[0]

#         if not str(self.config.device).startswith("cuda"):
#             self.config.device = f"cuda:{self.config.device}"

#         self.device = self.config.device
#         self.original_layer = None

#         # Ensure proper formatting (GRACE edits layers not weights matrices)
#         suffixes = [".weight", ".bias"]
#         self.layer = layer.rsplit(".", 1)[0] if any(layer.endswith(x) for x in suffixes) else layer

#         transpose = False
#         if "momu" in self.config.model_name.lower():
#             transpose = True

#         # Add GRACE to chosen layers
#         edit_module = parent_module(self.model, brackets_to_periods(self.layer))
#         layer_name = self.layer.rsplit(".", 1)[-1]
#         original_layer = getattr(edit_module, layer_name)
#         if type(original_layer) is not GRACEAdapter:
#             setattr(
#                 edit_module,
#                 layer_name,
#                 GRACEAdapter(config, original_layer, transpose=transpose).to(self.device)
#             )
#             self.original_layer = copy.deepcopy(original_layer)

#     def decode_ids(self, mol, num_beams, max_length):
#         return self.model.decode_ids(mol, num_beams, max_length)
    
#     def set_adaptor_training(self, training):
#         layer_name = self.layer.rsplit(".", 1)[-1]
#         edit_module = parent_module(self.model, brackets_to_periods(self.layer))
#         setattr(edit_module, layer_name, self.original_layer.to(self.device))
#         setattr(edit_module, "training", training)

#     def edit(self, tokens, edit_id):
#         # Handle batched inputs
#         key_ids = (tokens["text"]["input_ids"].clone() == -100).sum(dim=1) - 1

#         # Set attributes for the GRACE layer
#         grace_layer = resolve_attribute_chain(self.model, self.layer)
#         setattr(grace_layer, "key_ids", key_ids)
#         setattr(grace_layer, "edit_labels", tokens["text"]["input_ids"].clone())
#         setattr(grace_layer, "training", True)
#         setattr(grace_layer, "edit_ids", [edit_id] * len(key_ids))

#         self.losses = []
#         # Train GRACE value
#         for i in range(self.config.n_iter):
#             setattr(grace_layer, "iter", i)
            
#             outputs = self.model(tokens)
#             if i == 0:
#                 # optimizer = torch.optim.Adam(self.model.parameters(), self.config.edit_lr)
#                 optimizer = torch.optim.Adam(grace_layer.parameters(), self.config.edit_lr)
            
#             loss = outputs.loss
#             loss.backward()
#             optimizer.step()
#             optimizer.zero_grad()
#             self.losses.append(loss.detach().cpu().numpy())

#         self.loss = loss

#         # Update logging info
#         setattr(grace_layer, "training", False)
#         chosen_keys = getattr(grace_layer, "chosen_keys")
#         nkeys = len(getattr(grace_layer, "keys"))

#         self.log_dict["chosen_keys"] = chosen_keys
#         self.log_dict["nkeys"] = nkeys

class GRACE(EditableModel):
    def __init__(self, model, config, model_constructor):
        super().__init__(model, config, model_constructor)
        self.config = config
        self.log_dict = {}
        self.model = model
        self.config = config
        
        if not str(self.config.device).startswith("cuda"):
            self.config.device = f"cuda:{self.config.device}"
        
        self.device = self.config.device
        self.original_layers = {}
        self.layers = []
        
        # Handle multiple layers
        for layer in config.inner_params:
            # Ensure proper formatting (GRACE edits layers not weights matrices)
            suffixes = [".weight", ".bias"]
            processed_layer = layer.rsplit(".", 1)[0] if any(layer.endswith(x) for x in suffixes) else layer
            self.layers.append(processed_layer)
            
            transpose = False
            if "momu" in self.config.model_name.lower():
                transpose = True
            
            # Add GRACE to each chosen layer
            edit_module = parent_module(self.model, brackets_to_periods(processed_layer))
            layer_name = processed_layer.rsplit(".", 1)[-1]
            original_layer = getattr(edit_module, layer_name)
            
            if type(original_layer) is not GRACEAdapter:
                grace_adapter = GRACEAdapter(config, original_layer, transpose=transpose).to(self.device)
                setattr(edit_module, layer_name, grace_adapter)
                self.original_layers[processed_layer] = copy.deepcopy(original_layer)

    def decode_ids(self, mol, num_beams, max_length):
        return self.model.decode_ids(mol, num_beams, max_length)
    
    def set_adaptor_training(self, training):
        for layer in self.layers:
            layer_name = layer.rsplit(".", 1)[-1]
            edit_module = parent_module(self.model, brackets_to_periods(layer))
            setattr(edit_module, layer_name, self.original_layers[layer].to(self.device))
            setattr(edit_module, "training", training)

    def edit(self, tokens, edit_id):
        # Handle batched inputs
        key_ids = (tokens["text"]["input_ids"].clone() == -100).sum(dim=1) - 1
        
        # Set attributes for all GRACE layers
        for layer in self.layers:
            grace_layer = resolve_attribute_chain(self.model, layer)
            setattr(grace_layer, "key_ids", key_ids)
            setattr(grace_layer, "edit_labels", tokens["text"]["input_ids"].clone())
            setattr(grace_layer, "training", True)
            setattr(grace_layer, "edit_ids", [edit_id] * len(key_ids))
        
        self.losses = []
        # Train GRACE values for all layers
        for i in range(self.config.n_iter):
            # Set iteration number for all layers
            for layer in self.layers:
                grace_layer = resolve_attribute_chain(self.model, layer)
                setattr(grace_layer, "iter", i)
            
            outputs = self.model(tokens)
            if i == 0:
                # Create optimizers for all GRACE layers
                optimizers = []
                for layer in self.layers:
                    grace_layer = resolve_attribute_chain(self.model, layer)
                    optimizers.append(torch.optim.Adam(grace_layer.parameters(), self.config.edit_lr))
            
            loss = outputs.loss
            loss.backward()
            
            # Update all optimizers
            for optimizer in optimizers:
                optimizer.step()
                optimizer.zero_grad()
            
            self.losses.append(loss.detach().cpu().numpy())
        
        self.loss = loss
        
        # Update logging info for all layers
        self.log_dict["layer_info"] = {}
        for layer in self.layers:
            grace_layer = resolve_attribute_chain(self.model, layer)
            setattr(grace_layer, "training", False)
            chosen_keys = getattr(grace_layer, "chosen_keys")
            nkeys = len(getattr(grace_layer, "keys")) if hasattr(grace_layer, "keys") else 0
            
            self.log_dict["layer_info"][layer] = {
                "chosen_keys": chosen_keys,
                "nkeys": nkeys
            }
            

class GRACEAdapter(torch.nn.Module):
    def __init__(self, config, layer, transpose):
        super().__init__()
        
        self.layer = layer
        self.weight = self.layer.weight
        self.init_epsilon = config.eps
        self.dist_fn = config.dist_fn
        self.replacement = config.replacement
        self.device = layer.weight.device
        self.config = config
        self.num_pert = config.num_pert
        self.key_ids = None
        self.ensure_replace_token_loc = False

        if transpose:
            self.key_shape = layer.weight.shape[1]
            self.value_shape = layer.weight.shape[0]
        else:
            self.key_shape = layer.weight.shape[0]
            self.value_shape = layer.weight.shape[1]
        self.training = False

    def add_keys(self, new_keys, new_values, new_edit_ids):
        """Handle batched key additions"""
        if not hasattr(self, 'keys') or self.keys.nelement() == 0:
            self.keys = new_keys.detach()
            self.values = torch.nn.Parameter(new_values, requires_grad=True)
            self.epsilons = torch.tensor([self.init_epsilon] * len(new_keys), device=self.device).view(-1, 1)
            self.key_labels = self.edit_labels.tolist()
            self.edit_ids = new_edit_ids
            return

        self.keys = torch.vstack([self.keys, new_keys.detach()])
        self.values = torch.nn.Parameter(torch.vstack([self.values, new_values]), requires_grad=True)
        new_epsilons = torch.tensor([self.init_epsilon] * len(new_keys), device=self.device).view(-1, 1)
        self.epsilons = torch.vstack([self.epsilons, new_epsilons])
        self.key_labels.extend(self.edit_labels.tolist())
        self.edit_ids.extend(new_edit_ids)

    def delete_key(self, edit_id):
        """Remove a key and its associated data"""
        if not hasattr(self, 'keys') or not self.edit_ids:
            print("no keys")
            return
            
        if edit_id in self.edit_ids:
            indices = [i for i, eid in enumerate(self.edit_ids) if eid != edit_id]
            if not indices:
                # Remove all attributes if no keys remain
                delattr(self, 'keys')
                delattr(self, 'values')
                delattr(self, 'epsilons')
                delattr(self, 'key_labels')
                delattr(self, 'edit_ids')
                return
                
            self.keys = self.keys[indices]
            self.values = torch.nn.Parameter(self.values[indices], requires_grad=True)
            self.epsilons = self.epsilons[indices]
            self.key_labels = [self.key_labels[i] for i in indices]
            self.edit_ids = [self.edit_ids[i] for i in indices]
        else:
            print("not found")

    def forward(self, *args):
        # Run layer forward
        layer_out = self.layer(*args)
        batch_size = args[0].shape[0]

        if not self.training and not hasattr(self, 'keys'):
            return layer_out

        # Handle batched token editing
        if not self.training:
            if self.key_ids is None:
                token_to_edit = torch.tensor([args[0].shape[1] - 1] * batch_size, device=self.device)
            else:
                token_to_edit = torch.minimum(self.key_ids, 
                                           torch.tensor([args[0].shape[1] - 1] * batch_size, device=self.device))
        else:
            token_to_edit = torch.minimum(self.key_ids,
                                        torch.tensor([args[0].shape[1] - 1] * batch_size, device=self.device))

        # Extract queries for each item in batch
        queries = torch.stack([args[0][i, token_to_edit[i], :] for i in range(batch_size)])

        if self.training and self.iter == 0:
            # Initialize or update keys for each item in batch
            if not hasattr(self, 'keys') or self.keys.nelement() == 0:
                if self.config.val_init == "cold":
                    new_values = torch.rand(batch_size, self.value_shape, 
                                         requires_grad=True, device=self.device)
                else:  # warm
                    new_values = torch.stack([layer_out[i, token_to_edit[i], :].detach() 
                                           for i in range(batch_size)])
                self.add_keys(queries, new_values, self.edit_ids)
            else:
                # Compute distances for all queries to all keys
                dists = torch.cdist(self.keys, queries, p=2)
                min_dists, nearest_keys = dists.min(0)

                # Handle each query separately
                for i in range(batch_size):
                    if min_dists[i] > (self.init_epsilon + self.epsilons[nearest_keys[i]]):
                        # Add new key if no close match
                        if self.config.val_init == "cold":
                            new_value = torch.rand(1, self.value_shape, 
                                                requires_grad=True, device=self.device)
                        else:
                            new_value = layer_out[i, token_to_edit[i], :].detach().unsqueeze(0)
                        self.add_keys(queries[i].unsqueeze(0), new_value, [self.edit_ids[i]])
                    else:
                        # Handle conflicts and updates for existing keys
                        current_label = self.edit_labels[i]
                        nearest_label = torch.tensor(self.key_labels[nearest_keys[i]], device=self.device)
                        
                        if not torch.equal(current_label.float().mean(), 
                                         nearest_label.float().mean()):
                            # Split epsilon for conflicting labels
                            if self.config.val_init == "cold":
                                new_value = torch.rand(1, self.value_shape, 
                                                    requires_grad=True, device=self.device)
                            else:
                                new_value = layer_out[i, token_to_edit[i], :].detach().unsqueeze(0)
                            self.add_keys(queries[i].unsqueeze(0), new_value, [self.edit_ids[i]])
                            
                            # Update epsilons
                            self.epsilons[nearest_keys[i]] = (min_dists[i] / 2) - 1e-5
                            self.epsilons[-1] = min_dists[i] / 2
                        else:
                            # Update epsilon for matching labels
                            if min_dists[i] > self.epsilons[nearest_keys[i]]:
                                if self.config.eps_expand == "coverage":
                                    self.epsilons[nearest_keys[i]] = min_dists[i]
                                elif self.config.eps_expand == "moving_average":
                                    a = 0.5
                                    self.keys[nearest_keys[i]] = (
                                        a * self.keys[nearest_keys[i]] + 
                                        (1 - a) * queries[i]
                                    )
                                    self.epsilons[nearest_keys[i]] = min_dists[i]

        # Compute distances and find nearest keys for output
        if not hasattr(self, 'keys') or self.keys.nelement() == 0:
            return layer_out

        dists = torch.cdist(self.keys, queries, p=2)
        min_dists, chosen_keys = dists.min(0)
        self.chosen_keys = chosen_keys

        chosen_values = self.values[chosen_keys]
        eps = self.epsilons[chosen_keys]

        if self.config.val_train == "adv" and self.training:
            chosen_values = perturb_values(chosen_values, self.num_pert, self.device)

        # Apply replacements based on configuration
        if self.replacement == "replace_all":
            mask = (min_dists <= eps).view(-1, 1, 1)
            expanded_values = chosen_values.unsqueeze(1).repeat_interleave(
                layer_out.shape[1], 1)
            layer_out = torch.where(mask, expanded_values, layer_out)
        elif self.replacement == "replace_last":
            for i in range(batch_size):
                mask = (min_dists[i] <= eps[i]).view(-1)
                layer_out[i, token_to_edit[i]] = torch.where(
                    mask, chosen_values[i], layer_out[i, token_to_edit[i]])
        elif self.replacement == "replace_prompt":
            for i in range(batch_size):
                mask = (min_dists[i] <= eps[i]).view(-1)
                layer_out[i, :token_to_edit[i]] = torch.where(
                    mask, chosen_values[i], layer_out[i, :token_to_edit[i]])
        else:
            raise ValueError(f"Unknown replacement strategy: {self.replacement}")

        return layer_out