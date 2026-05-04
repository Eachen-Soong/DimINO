from models.CROP.CROP import *



class CRNO2d_VAE(nn.Module):
    def __init__(self,
                in_dim,                    # Number of input channels.
                out_dim,                   # Number of input channels.
                in_out_size,               # Input and output spacial size
                latent_size,               # Latent spacial size
                modes,
                N_layers,                  # Number of (D) or (U) blocks in the network
                N_res = 4,                 # Number of (R) blocks per level (except the neck)
                N_res_neck = 6,            # Number of (R) blocks in the neck
                ini_channel = 32,   # How the number of channels evolve?
                use_bn = True,             # Add BN? We do not add BN in lifting/projection layer
                size_ratio = 4/3,           # spacial size rate
                ):

        super(CRNO2d, self).__init__()

        self.N_layers = int(N_layers)         # Number od (D) & (U) Blocks
        self.lift_dim = ini_channel//2 # Input is lifted to the half of channel_multiplier dimension
        self.in_dim   = in_dim
        self.out_dim  = out_dim
        self.ini_channel  = ini_channel  # The growth of the channels
        self.in_out_size = in_out_size
        self.latent_size = latent_size
        self.modes = modes
        self.size_ratio = size_ratio

        ######## Num of channels/features - evolution ########

        self.encoder_features = [self.lift_dim] # How the features in Encoder evolve (number of features)
        for i in range(self.N_layers):
            self.encoder_features.append(2 ** i *   self.ini_channel)

        self.decoder_features_in = self.encoder_features[1:] # How the features in Decoder evolve (number of features)
        self.decoder_features_in.reverse()
        self.decoder_features_out = self.encoder_features[:-1]
        self.decoder_features_out.reverse()

        for i in range(1, self.N_layers):
            self.decoder_features_in[i] = 2*self.decoder_features_in[i] #Pad the outputs of the resnets (we must multiply by 2 then)
        
        #print(self.encoder_features)
        #print(self.decoder_features_in)
        #print(self.decoder_features_out)
        ######## Spatial sizes of channels - evolution ########

        self.encoder_sizes = []
        self.decoder_sizes = []
        for i in range(self.N_layers + 1):
            self.encoder_sizes.append(latent_size // 2 ** i)
            self.decoder_sizes.append(latent_size // 2 ** (self.N_layers - i))
        #print(self.encoder_sizes)
        #print(self.decoder_sizes)

        ######## Define Lift and Project blocks ########

        self.lift   = LiftBlock(in_channels = in_dim + 2,
                                        out_channels = self.encoder_features[0],
                                        out_size = latent_size,
                                        modes1 = modes,
                                        modes2 = modes,
                                        size_ratio = self.size_ratio
                                        )

        self.project   = ProjectBlock(in_channels = self.encoder_features[0] + self.decoder_features_out[-1],
                                            out_channels = out_dim,
                                            out_size = in_out_size,
                                            modes1 = modes,
                                            modes2 = modes,
                                            size_ratio = self.size_ratio
                                            )

        ######## Define Encoder, ED Linker and Decoder networks ########

        self.encoder         = nn.ModuleList([(CNOBlock(in_channels  = self.encoder_features[i],
                                                        out_channels = self.encoder_features[i+1],
                                                        in_size      = self.encoder_sizes[i],
                                                        out_size     = self.encoder_sizes[i+1],
                                                        use_bn       = use_bn,
                                                        size_ratio    = self.size_ratio,
                                                        ))
                                                for i in range(self.N_layers)])

        # After the ResNets are executed, the sizes of encoder and decoder might not match (if out_size>1)
        # We must ensure that the sizes are the same, by aplying CNO Blocks
        self.ED_expansion     = nn.ModuleList([(CNOBlock(in_channels = self.encoder_features[i],
                                                        out_channels = self.encoder_features[i],
                                                        in_size      = self.encoder_sizes[i],
                                                        out_size     = self.decoder_sizes[self.N_layers - i],
                                                        use_bn       = use_bn,
                                                        size_ratio    = self.size_ratio,
                                                        ))
                                                for i in range(self.N_layers + 1)])

        self.decoder         = nn.ModuleList([(CNOBlock(in_channels  = self.decoder_features_in[i],
                                                        out_channels = self.decoder_features_out[i],
                                                        in_size      = self.decoder_sizes[i],
                                                        out_size     = self.decoder_sizes[i+1],
                                                        use_bn       = use_bn,
                                                        size_ratio    = self.size_ratio,
                                                        ))
                                                for i in range(self.N_layers)])

        #### Define ResNets Blocks 

        # Here, we define ResNet Blocks.

        # Operator UNet:
        # Outputs of the middle networks are patched (or padded) to corresponding sets of feature maps in the decoder

        self.res_nets = []
        self.N_res = int(N_res)
        self.N_res_neck = int(N_res_neck)

        # Define the ResNet networks (before the neck)
        for l in range(self.N_layers):
            self.res_nets.append(ResNet(channels = self.encoder_features[l],
                                        size = self.encoder_sizes[l],
                                        num_blocks = self.N_res,
                                        use_bn = use_bn))

        self.res_net_neck = ResNet(channels = self.encoder_features[self.N_layers],
                                    size = self.encoder_sizes[self.N_layers],
                                    num_blocks = self.N_res_neck,
                                    use_bn = use_bn)

        self.res_nets = torch.nn.Sequential(*self.res_nets)

    def forward(self, *args,**kwargs):
        x = kwargs.get("x", None)
        # TODO: noise
        noise = kwargs.get("noise", None)
        y = kwargs.get("y", None)
        # boundary_velocity = kwargs.get("boundary_velocity", None)
        # print("bv:",boundary_velocity)
        # print("1: ", x.shape)  
        # print("2: ", y.shape)

        if x is None and len(args) > 0:
            x = args[0]
        if x is None:
            raise ValueError("Model forward() requires 'x' as input.")
        # if y is not None:
        #     print(f"[DEBUG] y shape (from kwargs): {y.shape}")
        # else:
        #     print("[DEBUG] y is not passed into forward")
        # print(f"x shape BEFORE grid cat: {x.shape}")
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((x, grid), dim=1)
    
        #print("1: ", x.shape)        
        x = self.lift(x) #Execute Lift
        # print("2: ", x.shape)   
        skip = []
       
        # Execute Encoder
        for i in range(self.N_layers):

            #Apply ResNet & save the result
            y = self.res_nets[i](x)
            #print("3: ", i, y.shape)   
            skip.append(y)

            # Apply (D) block
            x = self.encoder[i](x)
            #print("4: ", i, x.shape)   
        
        # Apply the deepest ResNet (bottle neck)
        x = self.res_net_neck(x)
        # print("5: ", x.shape)   
        # TODO: noise the x here with the given noise
        # Execute Decode
        for i in range(self.N_layers):

            # Apply (I) block (ED_expansion) & cat if needed
            if i == 0:
                x = self.ED_expansion[self.N_layers - i](x) #BottleNeck : no cat
                #print("6: ", i, x.shape)   
            else:
                x = torch.cat((x, self.ED_expansion[self.N_layers - i](skip[-i])),1)
                #print("6: ", i, x.shape)   
            # Apply (U) block
            x = self.decoder[i](x)
            #print("7: ", i, x.shape)   

        # Cat & Execute Projetion
        x = torch.cat((x, self.ED_expansion[0](skip[0])),1)
        # print("8: ", x.shape)
        x = self.project(x)
        # print("9: ", x.shape)
        # print(f"[DEBUG] x before return: {x.shape}")
        return x
        
        
    def get_grid(self, shape, device):
        batchsize, size_x, size_y = shape[0], shape[2], shape[3]
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float, device=device)
        gridx = gridx.reshape(1, 1, size_x, 1).repeat([batchsize, 1, 1, size_y])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float, device=device)
        gridy = gridy.reshape(1, 1, 1, size_y).repeat([batchsize, 1, size_x, 1])
        return torch.cat((gridx, gridy), dim=1)
    
    
    def print_size(self):
        nparams = 0
        nbytes = 0

        for param in self.parameters():
            nparams += param.numel()
            nbytes += param.data.element_size() * param.numel()

        print(f'Total number of model parameters in CRNO: {nparams} (~{format_tensor_size(nbytes)})')

        return nparams
        
