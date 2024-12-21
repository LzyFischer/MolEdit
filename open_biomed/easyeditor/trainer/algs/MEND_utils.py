from torch.nn import TransformerEncoderLayer, MultiheadAttention
import torch.nn as nn
import torch
import pdb

# self.mend_encode = nn.ModuleDict(
#     {
#         n.replace(".", "#"): GradientTransform(
#             self.get_shape(p)[0], 768, config
#         )
#         for (n, p) in _inner_params(
#             model.named_parameters(), self.config.inner_params
#         )
#     }
# )

# self.mend_decode = nn.ModuleDict(
#     {
#         n.replace(".", "#"): GradientTransform(
#             768, self.get_shape(p)[1], config
#         )
#         for (n, p) in _inner_params(
#             model.named_parameters(), self.config.inner_params
#         )
#     }
# )

# class TransformedFactorsRelation(nn.Module):
#     def __init__(self, hidden_dim=768):
#         super().__init__()
#         self.transformers_x = TransformerEncoderLayer(hidden_dim, nhead=1)
#         self.transformers_delta = TransformerEncoderLayer(hidden_dim, nhead=1)

def transformed_factors_relation(mend_encode, mend_decode, inner_params, get_shape_func, shape_dict, shared, transformers_x, transformers_delta):
    """
    MLP mend take each x, delta as input, but we need to take all the _inner_params at input?
    or can we 
    """
    get_shape = get_shape_func

    if shared:
        param_idx = (
            lambda n, p: shape_dict[get_shape(p)].index(n)
            if shared
            else None
        )  # noqa: E731

        transformed_factors = {
            n: mend_encode[str(tuple(get_shape(p)))](
                p.__x__, p.__delta__, param_idx(n, p)
            )
            for n, p in inner_params
        }

        transformed_factors_value = list(transformed_factors.values())
        transformed_x = torch.stack([t[0] for t in transformed_factors_value])
        transformed_delta = torch.stack([t[1] for t in transformed_factors_value])

        transformed_x = transformed_x.transpose(0, 1)
        transformed_delta = transformed_delta.transpose(0, 1)

        transformed_x = transformed_x + 0.1 * transformers_x(transformed_x, transformed_x, transformed_x)[0]
        transformed_delta = transformed_delta + 0.1 * transformers_delta(transformed_delta, transformed_delta, transformed_delta)[0]

        transformed_x = transformed_x.transpose(0, 1)
        transformed_delta = transformed_delta.transpose(0, 1)

        # transformed_factors = {
        #     n: mend_decode[str(tuple(get_shape(p)))](
        #         transformed_factors[n][0], transformed_factors[n][1], param_idx(n, p)
        #     )
        #     for i, (n, p) in enumerate(
        #         inner_params
        #     )
        # }

        transformed_factors = {
            n: mend_decode[str(tuple(get_shape(p)))](
                transformed_x[i], transformed_delta[i], param_idx(n, p)
            )
            for i, (n, p) in enumerate(
                inner_params
            )
        }

        return transformed_factors
    else:
        transformed_factors = {
            n: mend_encode[n.replace(".", "#")](p.__x__, p.__delta__)
            for n, p in inner_params
        }

        transformed_factors_value = list(transformed_factors.values())
        transformed_x = torch.stack([t[0] for t in transformed_factors_value[:2]])
        transformed_delta = torch.stack([t[1] for t in transformed_factors_value])

        transformed_x = transformed_x.transpose(0, 1)
        transformed_delta = transformed_delta.transpose(0, 1)


        transformed_x = transformed_x + 0.1 * transformers_x(transformed_x, transformed_x, transformed_x)
        transformed_delta = transformed_delta + 0.1 * transformers_delta(transformed_delta, transformed_delta, transformed_delta)

        transformed_x = transformed_x.transpose(0, 1)
        transformed_delta = transformed_delta.transpose(0, 1)

        transformed_factors = {
            n: mend_encode[n.replace(".", "#")](transformed_x[i], transformed_delta[i])
            for i, (n, p) in enumerate(
                inner_params
            )
        }

        return transformed_factors








    # all_x = Transformers(all_x)
    # all_delta = Transformers(all_delta)

    # x1, delta1 = BMLP1(x1, delta1)
    # x2, delta2 = BMLP1(x2, delta2)
    # x3, delta3 = BMLP2(x3, delta3)
    # x4, delta4 = BMLP2(x4, delta4)
