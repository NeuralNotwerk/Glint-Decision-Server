// gvk.hpp: the small amount of Vulkan the Glint backend and its probe need.
// One device, one compute queue, storage buffers, compute pipelines with push
// descriptors, commands recorded in call order and submitted in batches.
// Errors are C++ exceptions (the ABI layer turns them into return codes).
//
// Nothing here knows about a model.

#ifndef GLINT_GVK_HPP
#define GLINT_GVK_HPP

#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace gvk {

inline void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string("vulkan: ") + what + " failed (VkResult " + std::to_string(static_cast<int>(r)) + ")");
}

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* map = nullptr; // host-visible buffers only
};

// A range of a buffer bound to one shader binding.
struct Bind {
    VkBuffer buf;
    VkDeviceSize offset;
    VkDeviceSize range;
};

struct Pipe {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkShaderModule module = VK_NULL_HANDLE;
    uint32_t bindings = 0;
};

struct CoopType {
    uint32_t m, n, k;
    VkComponentTypeKHR a, b, c, result;
    bool saturating;
    VkScopeKHR scope;
};

struct Options {
    int device = -1;         // index among the physical devices; -1 = first that is not a CPU rasteriser
    std::string pci;         // or a PCI address "dddd:bb:dd.f" (VK_EXT_pci_bus_info)
    bool allow_cpu = false;  // accept a software device (llvmpipe) when nothing else matches
};

struct Ctx {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;

    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memprops{};
    VkPhysicalDeviceShaderIntegerDotProductProperties dotprops{};
    VkPhysicalDeviceSubgroupSizeControlProperties sgprops{};
    std::vector<std::string> extensions;
    std::vector<CoopType> coop;
    bool has_f16 = false, has_i8 = false, has_i16 = false, has_store8 = false, has_store16 = false, has_dot = false;
    bool has_coop = false, has_float8 = false, has_float8_coop = false, has_bf16 = false, has_budget = false, has_push = false;
    bool has_sgsize = false, has_full_subgroups = false;
    std::string pci_address;
    // extension entry points (the loader does not export them)
    PFN_vkCmdPushDescriptorSetKHR push_descriptors = nullptr;

    // recording state
    struct Batch {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        bool busy = false;
    };
    std::vector<Batch> batches;
    int cur = -1;           // batch being recorded, -1 = none
    uint32_t pending = 0;   // dispatches recorded in it
    uint32_t flush_every = 64;
    uint64_t dispatches = 0, submits = 0;

    bool ext(const char* name) const {
        for (auto& e : extensions)
            if (e == name) return true;
        return false;
    }

    void open(const Options& o) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "glint";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        check(vkCreateInstance(&ici, nullptr, &inst), "vkCreateInstance");
        uint32_t n = 0;
        check(vkEnumeratePhysicalDevices(inst, &n, nullptr), "vkEnumeratePhysicalDevices");
        std::vector<VkPhysicalDevice> pds(n);
        if (n) vkEnumeratePhysicalDevices(inst, &n, pds.data());
        std::string seen;
        int pick = -1, cpu = -1;
        for (uint32_t i = 0; i < n; i++) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(pds[i], &p);
            std::string addr = pci_of(pds[i]);
            seen += " [" + std::to_string(i) + "] " + p.deviceName + (addr.empty() ? "" : " @" + addr) + ";";
            if (p.apiVersion < VK_API_VERSION_1_3) continue;
            if (!o.pci.empty()) {
                if (addr == o.pci) pick = static_cast<int>(i);
            } else if (o.device >= 0) {
                if (static_cast<int>(i) == o.device) pick = o.device;
            } else if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
                if (cpu < 0) cpu = static_cast<int>(i);
            } else if (pick < 0) pick = static_cast<int>(i);
        }
        if (pick < 0 && o.allow_cpu) pick = cpu;
        if (pick < 0) throw std::runtime_error("vulkan: no usable Vulkan 1.3 device (asked for " +
                                               (o.pci.empty() ? "device " + std::to_string(o.device) : "pci " + o.pci) + "); found:" + seen);
        pd = pds[pick];
        pci_address = pci_of(pd);
        vkGetPhysicalDeviceProperties(pd, &props);
        vkGetPhysicalDeviceMemoryProperties(pd, &memprops);

        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> eps(ne);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &ne, eps.data());
        for (auto& e : eps) extensions.push_back(e.extensionName);

        // features
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceShaderFloat8FeaturesEXT ff8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
        VkPhysicalDeviceShaderBfloat16FeaturesKHR fbf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
        f2.pNext = &f11;
        f11.pNext = &f12;
        f12.pNext = &f13;
        void** tail = &f13.pNext;
        const bool e_cm = ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME), e_f8 = ext(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME),
                   e_bf = ext(VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME);
        if (e_cm) { *tail = &fcm; tail = &fcm.pNext; }
        if (e_f8) { *tail = &ff8; tail = &ff8.pNext; }
        if (e_bf) { *tail = &fbf; tail = &fbf.pNext; }
        vkGetPhysicalDeviceFeatures2(pd, &f2);
        has_f16 = f12.shaderFloat16;
        has_i8 = f12.shaderInt8;
        has_i16 = f2.features.shaderInt16;
        has_store8 = f12.storageBuffer8BitAccess;
        has_store16 = f11.storageBuffer16BitAccess;
        has_dot = f13.shaderIntegerDotProduct;
        has_coop = e_cm && fcm.cooperativeMatrix;
        has_float8 = e_f8 && ff8.shaderFloat8;
        has_float8_coop = e_f8 && ff8.shaderFloat8CooperativeMatrix;
        has_bf16 = e_bf && fbf.shaderBFloat16Type;
        has_budget = ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        has_push = ext(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) || props.apiVersion >= VK_API_VERSION_1_4;
        has_sgsize = f13.subgroupSizeControl;
        has_full_subgroups = f13.computeFullSubgroups;
        if (!has_push) throw std::runtime_error("vulkan: the device lacks VK_KHR_push_descriptor");

        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        dotprops.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
        sgprops.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        p2.pNext = &dotprops;
        dotprops.pNext = &sgprops;
        vkGetPhysicalDeviceProperties2(pd, &p2);

        if (has_coop) {
            uint32_t nc = 0;
            auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            std::vector<VkCooperativeMatrixPropertiesKHR> cp;
            if (get) {
                get(pd, &nc, nullptr);
                cp.assign(nc, VkCooperativeMatrixPropertiesKHR{VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
                get(pd, &nc, cp.data());
            }
            for (auto& c : cp) coop.push_back({c.MSize, c.NSize, c.KSize, c.AType, c.BType, c.CType, c.ResultType, c.saturatingAccumulation != 0, c.scope});
        }

        // queue
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
        int fam = -1;
        for (uint32_t i = 0; i < nq; i++)
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                fam = static_cast<int>(i);
                break;
            }
        if (fam < 0) throw std::runtime_error("vulkan: no compute queue");
        qfam = static_cast<uint32_t>(fam);

        // enable only what was reported
        VkPhysicalDeviceFeatures2 e2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR ecm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        e2.features.shaderInt16 = f2.features.shaderInt16;
        e2.features.shaderInt64 = f2.features.shaderInt64;
        e11.storageBuffer16BitAccess = f11.storageBuffer16BitAccess;
        e12.shaderFloat16 = f12.shaderFloat16;
        e12.shaderInt8 = f12.shaderInt8;
        e12.storageBuffer8BitAccess = f12.storageBuffer8BitAccess;
        e13.shaderIntegerDotProduct = f13.shaderIntegerDotProduct;
        e13.subgroupSizeControl = f13.subgroupSizeControl;
        e13.computeFullSubgroups = f13.computeFullSubgroups;
        e13.maintenance4 = f13.maintenance4;
        e2.pNext = &e11;
        e11.pNext = &e12;
        e12.pNext = &e13;
        std::vector<const char*> want;
        if (props.apiVersion < VK_API_VERSION_1_4 || ext(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) want.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
        if (has_coop) {
            ecm.cooperativeMatrix = VK_TRUE;
            e13.pNext = &ecm;
            want.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        }
        VkPhysicalDeviceShaderFloat8FeaturesEXT ef8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT};
        if (has_float8 && has_float8_coop) {
            ef8.shaderFloat8 = ef8.shaderFloat8CooperativeMatrix = VK_TRUE;
            ef8.pNext = e13.pNext;
            e13.pNext = &ef8;
            want.push_back(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
        }
        if (has_budget) want.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.pNext = &e2;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(want.size());
        dci.ppEnabledExtensionNames = want.data();
        check(vkCreateDevice(pd, &dci, nullptr, &dev), "vkCreateDevice");
        vkGetDeviceQueue(dev, qfam, 0, &queue);
        push_descriptors = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSetKHR"));
        if (!push_descriptors) push_descriptors = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(vkGetDeviceProcAddr(dev, "vkCmdPushDescriptorSet"));
        if (!push_descriptors) throw std::runtime_error("vulkan: vkCmdPushDescriptorSet is not available");
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = qfam;
        check(vkCreateCommandPool(dev, &pci, nullptr, &pool), "vkCreateCommandPool");
    }

    std::string pci_of(VkPhysicalDevice d) const {
        uint32_t ne = 0;
        vkEnumerateDeviceExtensionProperties(d, nullptr, &ne, nullptr);
        std::vector<VkExtensionProperties> eps(ne);
        vkEnumerateDeviceExtensionProperties(d, nullptr, &ne, eps.data());
        bool has = false;
        for (auto& e : eps)
            if (!std::strcmp(e.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME)) has = true;
        if (!has) return "";
        VkPhysicalDevicePCIBusInfoPropertiesEXT bus{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &bus;
        vkGetPhysicalDeviceProperties2(d, &p2);
        char s[32];
        std::snprintf(s, sizeof(s), "%04x:%02x:%02x.%x", bus.pciDomain, bus.pciBus, bus.pciDevice, bus.pciFunction);
        return s;
    }

    void close() {
        if (dev) {
            vkDeviceWaitIdle(dev);
            for (auto& b : batches)
                if (b.fence) vkDestroyFence(dev, b.fence, nullptr);
            if (pool) vkDestroyCommandPool(dev, pool, nullptr);
            vkDestroyDevice(dev, nullptr);
        }
        if (inst) vkDestroyInstance(inst, nullptr);
        dev = VK_NULL_HANDLE;
        inst = VK_NULL_HANDLE;
    }

    // Device memory in use and available to this process, from VK_EXT_memory_budget (0, 0 if absent).
    void memory(uint64_t* total, uint64_t* free_) const {
        *total = 0;
        *free_ = 0;
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 m{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
        if (has_budget) m.pNext = &b;
        vkGetPhysicalDeviceMemoryProperties2(pd, &m);
        for (uint32_t i = 0; i < m.memoryProperties.memoryHeapCount; i++)
            if (m.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                *total += m.memoryProperties.memoryHeaps[i].size;
                if (has_budget) *free_ += b.heapBudget[i] > b.heapUsage[i] ? b.heapBudget[i] - b.heapUsage[i] : 0;
            }
    }

    Buf make(VkDeviceSize size, bool host) {
        Buf b;
        b.size = size ? size : 4;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = b.size;
        bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(dev, &bi, nullptr, &b.buf), "vkCreateBuffer");
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, b.buf, &mr);
        const VkMemoryPropertyFlags hostf = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        int type = -1;
        // device buffers: device-local, preferably not host-visible; host buffers: host-visible, preferably cached
        for (int pass = 0; pass < 2 && type < 0; pass++)
            for (uint32_t i = 0; i < memprops.memoryTypeCount; i++) {
                if (!(mr.memoryTypeBits & (1u << i))) continue;
                const VkMemoryPropertyFlags f = memprops.memoryTypes[i].propertyFlags;
                bool ok;
                if (host) ok = (f & hostf) == hostf && (pass == 1 || (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
                else ok = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && (pass == 1 || !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
                if (ok) {
                    type = static_cast<int>(i);
                    break;
                }
            }
        if (type < 0) {
            vkDestroyBuffer(dev, b.buf, nullptr);
            throw std::runtime_error("vulkan: no memory type for a buffer");
        }
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = static_cast<uint32_t>(type);
        VkResult r = vkAllocateMemory(dev, &ai, nullptr, &b.mem);
        if (r != VK_SUCCESS) {
            vkDestroyBuffer(dev, b.buf, nullptr);
            throw std::runtime_error("vulkan: out of device memory allocating " + std::to_string(static_cast<unsigned long long>(mr.size >> 20)) + " MiB");
        }
        check(vkBindBufferMemory(dev, b.buf, b.mem, 0), "vkBindBufferMemory");
        if (host) check(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map), "vkMapMemory");
        return b;
    }

    void destroy(Buf& b) {
        if (b.buf) vkDestroyBuffer(dev, b.buf, nullptr);
        if (b.mem) vkFreeMemory(dev, b.mem, nullptr);
        b = Buf{};
    }

    // spec: (constant id, value) pairs. subgroup: required subgroup size (0 = the driver's choice).
    Pipe pipeline(const uint32_t* spv, size_t bytes, uint32_t bindings, const std::vector<std::pair<uint32_t, uint32_t>>& spec = {},
                  uint32_t subgroup = 0, bool full_subgroups = false) {
        Pipe p;
        p.bindings = bindings;
        std::vector<VkDescriptorSetLayoutBinding> lb(bindings);
        for (uint32_t i = 0; i < bindings; i++) {
            lb[i].binding = i;
            lb[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            lb[i].descriptorCount = 1;
            lb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        li.bindingCount = bindings;
        li.pBindings = lb.data();
        check(vkCreateDescriptorSetLayout(dev, &li, nullptr, &p.dsl), "vkCreateDescriptorSetLayout");
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &p.dsl;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &pr;
        check(vkCreatePipelineLayout(dev, &pl, nullptr, &p.layout), "vkCreatePipelineLayout");
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = bytes;
        mi.pCode = spv;
        check(vkCreateShaderModule(dev, &mi, nullptr, &p.module), "vkCreateShaderModule");
        std::vector<VkSpecializationMapEntry> se(spec.size());
        std::vector<uint32_t> sv(spec.size());
        for (size_t i = 0; i < spec.size(); i++) {
            se[i] = {spec[i].first, static_cast<uint32_t>(i * 4), 4};
            sv[i] = spec[i].second;
        }
        VkSpecializationInfo si{static_cast<uint32_t>(se.size()), se.data(), sv.size() * 4, sv.data()};
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        rs.requiredSubgroupSize = subgroup;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = p.module;
        ci.stage.pName = "main";
        if (!spec.empty()) ci.stage.pSpecializationInfo = &si;
        if (subgroup && has_sgsize) ci.stage.pNext = &rs;
        if (full_subgroups && has_full_subgroups) ci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        ci.layout = p.layout;
        VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipeline);
        if (r != VK_SUCCESS) {
            destroy(p);
            check(r, "vkCreateComputePipelines");
        }
        return p;
    }

    void destroy(Pipe& p) {
        if (p.pipeline) vkDestroyPipeline(dev, p.pipeline, nullptr);
        if (p.module) vkDestroyShaderModule(dev, p.module, nullptr);
        if (p.layout) vkDestroyPipelineLayout(dev, p.layout, nullptr);
        if (p.dsl) vkDestroyDescriptorSetLayout(dev, p.dsl, nullptr);
        p = Pipe{};
    }

    VkCommandBuffer recording() {
        if (cur >= 0) return batches[cur].cmd;
        for (size_t i = 0; i < batches.size() && cur < 0; i++) {
            Batch& b = batches[i];
            if (b.busy && vkGetFenceStatus(dev, b.fence) == VK_SUCCESS) b.busy = false;
            if (!b.busy) cur = static_cast<int>(i);
        }
        if (cur < 0) {
            if (batches.size() >= 64) { // do not let submissions pile up without bound
                wait_all();
                cur = 0;
            } else {
                Batch b;
                VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
                ai.commandPool = pool;
                ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                ai.commandBufferCount = 1;
                check(vkAllocateCommandBuffers(dev, &ai, &b.cmd), "vkAllocateCommandBuffers");
                VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
                check(vkCreateFence(dev, &fi, nullptr, &b.fence), "vkCreateFence");
                batches.push_back(b);
                cur = static_cast<int>(batches.size()) - 1;
            }
        }
        Batch& b = batches[cur];
        vkResetFences(dev, 1, &b.fence);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(b.cmd, &bi), "vkBeginCommandBuffer");
        pending = 0;
        return b.cmd;
    }

    void barrier(VkCommandBuffer cmd) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    // Record one dispatch after everything recorded before it (a barrier orders them).
    void dispatch(const Pipe& p, const Bind* binds, uint32_t nbinds, const void* push, uint32_t push_bytes, uint32_t gx, uint32_t gy = 1,
                  uint32_t gz = 1) {
        if (nbinds != p.bindings) throw std::runtime_error("vulkan: binding count does not match the pipeline");
        if (!gx || !gy || !gz) return;
        VkCommandBuffer cmd = recording();
        barrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        VkDescriptorBufferInfo bi[16];
        VkWriteDescriptorSet wr[16];
        for (uint32_t i = 0; i < nbinds; i++) {
            bi[i] = {binds[i].buf, binds[i].offset, binds[i].range};
            wr[i] = VkWriteDescriptorSet{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr[i].dstBinding = i;
            wr[i].descriptorCount = 1;
            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr[i].pBufferInfo = &bi[i];
        }
        push_descriptors(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, nbinds, wr);
        if (push_bytes) vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
        vkCmdDispatch(cmd, gx, gy, gz);
        dispatches++;
        if (++pending >= flush_every) flush();
    }

    void copy(VkBuffer src, VkDeviceSize so, VkBuffer dst, VkDeviceSize doff, VkDeviceSize n) {
        if (!n) return;
        VkCommandBuffer cmd = recording();
        barrier(cmd);
        VkBufferCopy r{so, doff, n};
        vkCmdCopyBuffer(cmd, src, dst, 1, &r);
        pending++;
    }

    void fill(VkBuffer dst, VkDeviceSize off, VkDeviceSize n) { // zero a range (multiples of 4 bytes)
        VkCommandBuffer cmd = recording();
        barrier(cmd);
        vkCmdFillBuffer(cmd, dst, off, n, 0);
        pending++;
    }

    // Hand what is recorded to the device; returns at once.
    void flush() {
        if (cur < 0) return;
        Batch& b = batches[cur];
        check(vkEndCommandBuffer(b.cmd), "vkEndCommandBuffer");
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &b.cmd;
        VkResult r = vkQueueSubmit(queue, 1, &si, b.fence);
        cur = -1;
        pending = 0;
        check(r, "vkQueueSubmit");
        b.busy = true;
        submits++;
    }

    // Flush and wait for everything submitted. A lost device surfaces here.
    void wait_all() {
        flush();
        VkResult bad = VK_SUCCESS;
        for (auto& b : batches)
            if (b.busy) {
                VkResult r = vkWaitForFences(dev, 1, &b.fence, VK_TRUE, 120ull * 1000 * 1000 * 1000);
                if (r != VK_SUCCESS) bad = r;
                b.busy = false;
            }
        check(bad, "waiting for the device");
    }
};

inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline const char* component_name(VkComponentTypeKHR t) {
    switch (static_cast<int>(t)) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
    case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
    case VK_COMPONENT_TYPE_FLOAT64_KHR: return "f64";
    case VK_COMPONENT_TYPE_SINT8_KHR: return "s8";
    case VK_COMPONENT_TYPE_SINT16_KHR: return "s16";
    case VK_COMPONENT_TYPE_SINT32_KHR: return "s32";
    case VK_COMPONENT_TYPE_SINT64_KHR: return "s64";
    case VK_COMPONENT_TYPE_UINT8_KHR: return "u8";
    case VK_COMPONENT_TYPE_UINT16_KHR: return "u16";
    case VK_COMPONENT_TYPE_UINT32_KHR: return "u32";
    case VK_COMPONENT_TYPE_UINT64_KHR: return "u64";
    case VK_COMPONENT_TYPE_BFLOAT16_KHR: return "bf16";
    case VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT: return "f8e4m3";
    case VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT: return "f8e5m2";
    default: return "?";
    }
}

} // namespace gvk

#endif
