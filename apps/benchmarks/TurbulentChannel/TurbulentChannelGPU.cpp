#include "blockforest/Initialization.h"

#include "core/Environment.h"
#include "core/logging/Initialization.h"
#include "core/timing/RemainingTimeLogger.h"
#include "core/timing/TimingPool.h"

#include "field/AddToStorage.h"
#include "field/FlagField.h"
#include "field/vtk/VTKWriter.h"

#include "geometry/InitBoundaryHandling.h"

#include "gpu/AddGPUFieldToStorage.h"
#include "gpu/DeviceSelectMPI.h"
#include "gpu/FieldCopy.h"
#include "gpu/GPUWrapper.h"
#include "gpu/HostFieldAllocator.h"
#include "gpu/ParallelStreams.h"
#include "gpu/communication/UniformGPUScheme.h"

#include "lbm_generated/field/PdfField.h"
#include "lbm_generated/field/AddToStorage.h"
#include "lbm_generated/gpu/GPUPdfField.h"
#include "lbm_generated/gpu/AddToStorage.h"
#include "lbm_generated/gpu/UniformGeneratedGPUPdfPackInfo.h"
#include "lbm_generated/evaluation/PerformanceEvaluation.h"

#include "TurbulentChannelGPU_InfoHeader.h"
#include "TurbulentChannelGPU_Setter.h"
#include "TurbulentChannelGPU_Welford.h"
#include "TurbulentChannelGPU_WFB_bottom.h"
#include "TurbulentChannelGPU_WFB_top.h"

#include "TurbulentChannelGPU_NoSlip.h"
#include "TurbulentChannelGPU_FreeSlip_top.h"

#include <blockforest/all.h>
#include <core/all.h>
#include <domain_decomposition/all.h>
#include <field/all.h>
#include <geometry/all.h>
#include <timeloop/all.h>
#include <stencil/all.h>

#include <memory>
#include <cmath>
#include <string>
#include <iostream>
#include <sstream>
#include <filesystem>
#include <fstream>

using namespace walberla;

namespace walberla {

using StorageSpecification_T = lbm::TurbulentChannelGPUStorageSpecification;
using Stencil_T = StorageSpecification_T::Stencil;

using PdfFieldCpu_T = lbm_generated::PdfField< StorageSpecification_T >;
using PdfFieldGpu_T = lbm_generated::GPUPdfField< StorageSpecification_T >;

using FlagField_T = FlagField< uint8_t >;
using flag_t = uint8_t;

using SweepCollection_T = lbm::TurbulentChannelGPUSweepCollection;
using BoundaryCollection_T = lbm::TurbulentChannelGPUBoundaryCollection< FlagField_T >;

using gpu::communication::UniformGPUScheme;

using ScalarField_T = ::ScalarField_T;
using VelocityField_T = ::VelocityField_T;
using TensorField_T = field::GhostLayerField< real_t, 9 >;

using SetterGPU_T = pystencils::TurbulentChannelGPU_Setter;
using WelfordSweepGPU_T = pystencils::TurbulentChannelGPU_Welford;

using NoSlipGPU_T = lbm::TurbulentChannelGPU_NoSlip;
using FreeSlipTopGPU_T = lbm::TurbulentChannelGPU_FreeSlip_top;
using WFB_bottom_T = lbm::TurbulentChannelGPU_WFB_bottom;
using WFB_top_T = lbm::TurbulentChannelGPU_WFB_top;

inline real_t viscosityFromOmega(const real_t omega)
{
   return (real_t(1) / omega - real_t(0.5)) / real_t(3);
}

template<typename VelocityFieldLike_T>
void setVelocityFieldsGeostrophicPerturbed(const std::weak_ptr<StructuredBlockStorage>& forest,
                                           const BlockDataID & velocityFieldId,
                                           const BlockDataID & meanVelocityFieldId,
                                           const real_t geostrophicVelocityFlow,
                                           const real_t geostrophicVelocityRem,
                                           const real_t perturbationAmplitude,
                                           const uint_t channelHalfWidth,
                                           const uint_t wallAxis,
                                           const uint_t flowAxis)
{
   auto blocks = forest.lock();
   WALBERLA_CHECK_NOT_NULLPTR(blocks)

   const auto domainSize = blocks->getDomain().max();
   const auto remAxis = 3 - wallAxis - flowAxis;
   const auto delta = real_c(channelHalfWidth);

   for (auto block = blocks->begin(); block != blocks->end(); ++block)
   {
      auto * meanVelocityField = block->template getData<VelocityFieldLike_T>(meanVelocityFieldId);
      WALBERLA_CHECK_NOT_NULLPTR(meanVelocityField)
      auto * velocityField = block->template getData<VelocityFieldLike_T>(velocityFieldId);
      WALBERLA_CHECK_NOT_NULLPTR(velocityField)

      const auto ci = velocityField->xyzSizeWithGhostLayer();
      for (auto cellIt = ci.begin(); cellIt != ci.end(); ++cellIt)
      {
         Cell globalCell(*cellIt);
         blocks->transformBlockLocalToGlobalCell(globalCell, *block);

         Vector3<real_t> cellCenter;
         blocks->getCellCenter(cellCenter, globalCell);

         const auto rel_x = cellCenter[flowAxis] / domainSize[flowAxis];
         const auto rel_z = cellCenter[remAxis] / domainSize[remAxis];
         const auto rel_y = std::min(real_t(1), std::max(real_t(0), cellCenter[wallAxis] / std::max(real_t(1), delta)));

         const real_t verticalEnvelope = std::sin(math::pi * rel_y);
         const real_t horizontalModeA  = std::sin(real_t(2) * math::pi * rel_x) * std::sin(real_t(2) * math::pi * rel_z);
         const real_t horizontalModeB  = std::cos(real_t(4) * math::pi * rel_x) * std::sin(real_t(2) * math::pi * rel_z);

         Vector3<real_t> vel(real_t(0));
         vel[flowAxis] = geostrophicVelocityFlow + perturbationAmplitude * verticalEnvelope * horizontalModeA;
         vel[remAxis]  = geostrophicVelocityRem  + real_t(0.5) * perturbationAmplitude * verticalEnvelope * horizontalModeB;
         vel[wallAxis] = real_t(0.15) * perturbationAmplitude * verticalEnvelope * horizontalModeA;

         for (uint_t d = 0; d < 3; ++d)
         {
            velocityField->get(*cellIt, d) = vel[d];
            meanVelocityField->get(*cellIt, d) = vel[d];
         }
      }
   }
}

struct SimulationParameters
{
   SimulationParameters(const Config::BlockHandle & config)
   {
      channelHalfWidth = config.getParameter<uint_t>("channel_half_width");
      fullChannel = config.getParameter<bool>("full_channel", false);

      cylRadius = config.getParameter<uint_t>("cylinder_radius", cylRadius);
      obstacleType = config.getParameter<std::string>("obstacle_type", "cylinder");
      cubeHalfX    = config.getParameter<uint_t>("cube_half_x", 0);
      cubeHalfY    = config.getParameter<uint_t>("cube_half_y", 0);
      cubeHalfZ    = config.getParameter<uint_t>("cube_half_z", 0);
      objCenterFlowRel = config.getParameter<real_t>("obj_center_flow", 0.25_r);
      objCenterWallRel = config.getParameter<real_t>("obj_center_wall", 0.50_r);
      objCenterRemRel  = config.getParameter<real_t>("obj_center_rem",  0.50_r);
      cubeOnGround = config.getParameter<bool>("cube_on_ground", false);

      dxPhysical                   = config.getParameter<real_t>("dx_physical");
      z0Physical                   = config.getParameter<real_t>("z0_physical");
      coriolisParameterPhysical    = config.getParameter<real_t>("coriolis_parameter_physical", 0.0_r);
      geostrophicVelocityFlowPhysical = config.getParameter<real_t>("geostrophic_velocity_flow_physical");
      geostrophicVelocityRemPhysical  = config.getParameter<real_t>("geostrophic_velocity_rem_physical", 0.0_r);
      targetGeostrophicSpeedLB     = config.getParameter<real_t>("target_geostrophic_speed_lb");
      initializerPerturbationAmplitude = config.getParameter<real_t>("initializer_perturbation_amplitude", 0.002_r);

      omega = config.getParameter<real_t>("omega");

      WALBERLA_CHECK_GREATER(omega, real_t(0));
      WALBERLA_CHECK_LESS(omega, real_t(2));
      WALBERLA_CHECK_GREATER(dxPhysical, real_t(0));
      WALBERLA_CHECK_GREATER(z0Physical, real_t(0));
      WALBERLA_CHECK_GREATER(targetGeostrophicSpeedLB, real_t(0));

      viscosity = viscosityFromOmega(omega);
      WALBERLA_CHECK_GREATER(viscosity, real_t(0));

      const real_t geostrophicSpeedPhysical = std::sqrt(geostrophicVelocityFlowPhysical * geostrophicVelocityFlowPhysical +
                                                        geostrophicVelocityRemPhysical  * geostrophicVelocityRemPhysical);
      WALBERLA_CHECK_GREATER(geostrophicSpeedPhysical, real_t(0),
                             "Geostrophic speed magnitude must be > 0 for velocity-based scaling.");

      dtPhysical = targetGeostrophicSpeedLB * dxPhysical / geostrophicSpeedPhysical;
      geostrophicVelocityFlowLB = geostrophicVelocityFlowPhysical * dtPhysical / dxPhysical;
      geostrophicVelocityRemLB  = geostrophicVelocityRemPhysical  * dtPhysical / dxPhysical;
      geostrophicSpeedLB = std::sqrt(geostrophicVelocityFlowLB * geostrophicVelocityFlowLB +
                                     geostrophicVelocityRemLB  * geostrophicVelocityRemLB);

      coriolisParameterLB = coriolisParameterPhysical * dtPhysical;
      z0LB = z0Physical / dxPhysical;

      WALBERLA_CHECK_GREATER(z0LB, real_t(0));
      WALBERLA_CHECK_LESS(geostrophicSpeedLB, real_t(0.2),
                          "Target LB geostrophic speed is too large; reduce target_geostrophic_speed_lb.");

      timesteps = config.getParameter<uint_t>("timesteps", 0);
      const uint_t advectivePeriods = config.getParameter<uint_t>("advective_periods", 0);

      WALBERLA_ASSERT((timesteps != 0) != (advectivePeriods != 0),
                      "Either timesteps OR advective_periods must be given.")

      wallAxis = codegen::wallAxis;
      flowAxis = codegen::flowAxis;

      uint_t sizeFlowAxis      = config.getParameter<uint_t>("size_flow_axis", 0);
      uint_t sizeRemainingAxis = config.getParameter<uint_t>("size_remaining_axis", 0);

      WALBERLA_ASSERT_NOT_IDENTICAL(wallAxis, flowAxis, "Wall and flow axis must be different.")

      const auto sizeFactor = channelHalfWidth / uint_t(10);
      if (!sizeFlowAxis) sizeFlowAxis = sizeFactor * 64;
      if (!sizeRemainingAxis) sizeRemainingAxis = sizeFactor * 32;

      domainSize[wallAxis] = fullChannel ? 2 * channelHalfWidth : channelHalfWidth;
      domainSize[flowAxis] = sizeFlowAxis;
      domainSize[3 - wallAxis - flowAxis] = sizeRemainingAxis;

      periodicity[wallAxis] = false;

      boundaryCondition = config.getParameter<std::string>("wall_boundary_condition", "WFB");
      velocityFilterWidth = config.getParameter<real_t>("velocity_filter_width", 2.0_r);
      samplingShift = config.getParameter<uint_t>("sampling_shift", 0);

      const real_t referenceVelocityLB = std::max(geostrophicSpeedLB, real_t(1e-12));
      advectiveTimeSteps = uint_c(std::ceil(real_c(domainSize[flowAxis]) / referenceVelocityLB));

      if (advectivePeriods != 0)
      {
         timesteps = advectivePeriods * advectiveTimeSteps;
      }

      vtkFrequency = config.getParameter<uint_t>("vtk_frequency", 0);
      plotFrequency = config.getParameter<uint_t>("plot_frequency", 0);

      vtkStart = config.getParameter<uint_t>("vtk_start_timesteps", 0);
      const uint_t vtkStartPeriods = config.getParameter<uint_t>("vtk_start_periods", 0);
      if (vtkStartPeriods != 0) vtkStart = vtkStartPeriods * advectiveTimeSteps;

      plotStart = config.getParameter<uint_t>("plot_start_timesteps", 0);
      const uint_t plotStartPeriods = config.getParameter<uint_t>("plot_start_periods", 0);
      if (plotStartPeriods != 0) plotStart = plotStartPeriods * advectiveTimeSteps;

      if (plotFrequency)
      {
         timesteps = uint_c(std::ceil(real_c(timesteps) / real_c(plotFrequency))) * plotFrequency;
      }

      samplingStart = config.getParameter<uint_t>("sampling_start_timesteps", 0);
      const uint_t samplingStartPeriods = config.getParameter<uint_t>("sampling_start_periods", 0);
      if (samplingStartPeriods != 0) samplingStart = samplingStartPeriods * advectiveTimeSteps;

      samplingInterval = config.getParameter<uint_t>("sampling_interval_timesteps", 0);
      const uint_t samplingIntervalPeriods = config.getParameter<uint_t>("sampling_interval_periods", 0);
      if (samplingIntervalPeriods != 0) samplingInterval = samplingIntervalPeriods * advectiveTimeSteps;

      deltaPhysical = real_c(channelHalfWidth) * dxPhysical;
      timesteps += 1;
   }

   uint_t cylRadius{0};
   std::string obstacleType{"cylinder"};
   uint_t cubeHalfX{0}, cubeHalfY{0}, cubeHalfZ{0};
   real_t objCenterFlowRel{0.25_r};
   real_t objCenterWallRel{0.50_r};
   real_t objCenterRemRel{0.50_r};
   bool cubeOnGround{false};

   uint_t channelHalfWidth{};
   bool fullChannel{};
   Vector3<uint_t> domainSize{};
   Vector3<uint_t> periodicity{true};

   real_t omega{};
   real_t viscosity{};

   real_t dxPhysical{};
   real_t dtPhysical{};
   real_t deltaPhysical{};

   real_t z0Physical{};
   real_t z0LB{};

   real_t coriolisParameterPhysical{};
   real_t coriolisParameterLB{};

   real_t geostrophicVelocityFlowPhysical{};
   real_t geostrophicVelocityRemPhysical{};
   real_t geostrophicVelocityFlowLB{};
   real_t geostrophicVelocityRemLB{};
   real_t geostrophicSpeedLB{};
   real_t targetGeostrophicSpeedLB{};
   real_t initializerPerturbationAmplitude{};

   const real_t density{1.0};

   uint_t timesteps{};
   uint_t advectiveTimeSteps{};

   std::string boundaryCondition{};
   real_t velocityFilterWidth{};
   uint_t samplingShift{};

   uint_t wallAxis{};
   uint_t flowAxis{};

   uint_t vtkFrequency{};
   uint_t vtkStart{};
   uint_t plotFrequency{};
   uint_t plotStart{};
   uint_t samplingStart{};
   uint_t samplingInterval{};
};

namespace boundaries {

void createBoundaryConfig(const SimulationParameters & parameters, Config::Block & boundaryBlock)
{
   auto & bottomWall = boundaryBlock.createBlock("Border");
   bottomWall.addParameter("direction", stencil::dirToString[stencil::directionFromAxis(parameters.wallAxis, true)]);
   bottomWall.addParameter("walldistance", "-1");
   if (parameters.boundaryCondition == "NoSlip")
      bottomWall.addParameter("flag", "NoSlip");
   else if (parameters.boundaryCondition == "WFB")
      bottomWall.addParameter("flag", "WFB_bottom");

   auto & topWall = boundaryBlock.createBlock("Border");
   topWall.addParameter("direction", stencil::dirToString[stencil::directionFromAxis(parameters.wallAxis, false)]);
   topWall.addParameter("walldistance", "-1");
   if (parameters.fullChannel)
   {
      if (parameters.boundaryCondition == "NoSlip")
         topWall.addParameter("flag", "NoSlip");
      else if (parameters.boundaryCondition == "WFB")
         topWall.addParameter("flag", "WFB_top");
   }
   else
   {
      topWall.addParameter("flag", "FreeSlip");
   }
}

} // namespace boundaries

template< typename VelocityFieldLike_T >
class HorizontalMeanVelocityCalculator
{
public:
   HorizontalMeanVelocityCalculator(const std::weak_ptr<StructuredBlockStorage> & blocks,
                                    const BlockDataID meanVelocityId,
                                    const SimulationParameters & parameter)
      : blocks_(blocks)
      , meanVelocityId_(meanVelocityId)
      , flowDirection_(parameter.flowAxis)
      , remDirection_(3 - parameter.wallAxis - parameter.flowAxis)
   {
      const auto & domainSize = parameter.domainSize;

      Cell maxCell;
      maxCell[parameter.wallAxis] = int_c(parameter.channelHalfWidth) - 1;
      maxCell[flowDirection_] = int_c(domainSize[flowDirection_]) - 1;
      maxCell[remDirection_]  = int_c(domainSize[remDirection_]) - 1;
      ci_ = CellInterval(Cell{}, maxCell);

      numCells_ = real_c(parameter.channelHalfWidth * domainSize[flowDirection_] * domainSize[remDirection_]);
   }

   void calculate()
   {
      meanFlow_ = 0_r;
      meanRem_  = 0_r;

      auto blocks = blocks_.lock();
      WALBERLA_CHECK_NOT_NULLPTR(blocks)

      for (auto block = blocks->begin(); block != blocks->end(); ++block)
      {
         auto * meanVelocityField = block->template getData<VelocityFieldLike_T>(meanVelocityId_);
         WALBERLA_CHECK_NOT_NULLPTR(meanVelocityField)

         auto fieldSize = meanVelocityField->xyzSize();
         CellInterval localCi;
         blocks->transformGlobalToBlockLocalCellInterval(localCi, *block, ci_);
         fieldSize.intersect(localCi);

         auto * slicedField = meanVelocityField->getSlicedField(fieldSize);
         WALBERLA_CHECK_NOT_NULLPTR(slicedField)

         for (auto fieldIt = slicedField->beginXYZ(); fieldIt != slicedField->end(); ++fieldIt)
         {
            meanFlow_ += fieldIt[flowDirection_];
            meanRem_  += fieldIt[remDirection_];
         }
      }

      mpi::allReduceInplace< real_t >(meanFlow_, mpi::SUM);
      mpi::allReduceInplace< real_t >(meanRem_,  mpi::SUM);

      meanFlow_ /= numCells_;
      meanRem_  /= numCells_;
   }

   real_t meanFlow() const { return meanFlow_; }
   real_t meanRem()  const { return meanRem_; }

private:
   const std::weak_ptr<StructuredBlockStorage> blocks_{};
   const BlockDataID meanVelocityId_{};
   const uint_t flowDirection_{};
   const uint_t remDirection_{};

   CellInterval ci_{};
   real_t numCells_{};
   real_t meanFlow_{0_r};
   real_t meanRem_{0_r};
};

namespace {
void logSimulationParameterSummaryOnRoot(const SimulationParameters & p,
                                         const Vector3<uint_t> & numBlocks,
                                         const Vector3<uint_t> & cellsPerBlock)
{
    std::ostringstream oss;

    oss << "- Mapping / Physical Inputs:";
    oss << "\n + dx_physical: " << p.dxPhysical;
    oss << "\n + dt_physical (derived): " << p.dtPhysical;
    oss << "\n + channel_half_width (cells): " << p.channelHalfWidth;
    oss << "\n + delta_physical (half-height): " << p.deltaPhysical;
    oss << "\n + z0_physical / z0_LB: " << p.z0Physical << " / " << p.z0LB;
    oss << "\n + coriolis_parameter_physical / LB: " << p.coriolisParameterPhysical << " / " << p.coriolisParameterLB;
    oss << "\n + geostrophic_velocity_flow_phys / LB: " << p.geostrophicVelocityFlowPhysical << " / " << p.geostrophicVelocityFlowLB;
    oss << "\n + geostrophic_velocity_rem_phys / LB: " << p.geostrophicVelocityRemPhysical << " / " << p.geostrophicVelocityRemLB;
    oss << "\n + geostrophic_speed_LB: " << p.geostrophicSpeedLB;
    oss << "\n + initializer_perturbation_amplitude: " << p.initializerPerturbationAmplitude;

    oss << "\n- LBM / Numerics:";
    oss << "\n + omega (input): " << p.omega;
    oss << "\n + nu (lattice): " << p.viscosity;
    oss << "\n + wallAxis / flowAxis: " << p.wallAxis << " / " << p.flowAxis;
    oss << "\n + domainSize (cells): " << p.domainSize;
    oss << "\n + periodicity: " << p.periodicity;
    oss << "\n + numBlocks: " << numBlocks;
    oss << "\n + cellsPerBlock: " << cellsPerBlock;
    oss << "\n + timesteps: " << p.timesteps;
    oss << "\n + advective time (timesteps): " << p.advectiveTimeSteps;

    oss << "\n- Boundary / Output:";
    oss << "\n + full_channel: " << (p.fullChannel ? "true" : "false");
    oss << "\n + wall_boundary_condition: " << p.boundaryCondition;
    oss << "\n + velocity_filter_width: " << p.velocityFilterWidth;
    oss << "\n + vtkFrequency / vtkStart: " << p.vtkFrequency << " / " << p.vtkStart;
    oss << "\n + plotFrequency / plotStart: " << p.plotFrequency << " / " << p.plotStart;
    oss << "\n + samplingStart / interval: " << p.samplingStart << " / " << p.samplingInterval;

    WALBERLA_LOG_INFO_ON_ROOT("TurbulentChannel Parameter Summary:\n" << oss.str());
}
} // namespace

int main(int argc, char** argv)
{
   Environment walberlaEnv(argc, argv);
   gpu::selectDeviceBasedOnMpiRank();

   if (!walberlaEnv.config())
      WALBERLA_ABORT("No configuration file specified!")

   logging::Logging::instance()->setLogLevel(logging::Logging::INFO);

   WALBERLA_GPU_CHECK(gpuPeekAtLastError())

   const auto channelParameter = walberlaEnv.config()->getOneBlock("TurbulentChannel");
   SimulationParameters simulationParameters(channelParameter);

   std::shared_ptr<StructuredBlockForest> blocks;

   {
      Vector3<uint_t> numBlocks;
      Vector3<uint_t> cellsPerBlock;
      blockforest::calculateCellDistribution(simulationParameters.domainSize,
                                             uint_c(mpi::MPIManager::instance()->numProcesses()),
                                             numBlocks, cellsPerBlock);
      logSimulationParameterSummaryOnRoot(simulationParameters, numBlocks, cellsPerBlock);

      const auto & periodicity = simulationParameters.periodicity;
      auto & domainSize = simulationParameters.domainSize;
      const Vector3<uint_t> newDomainSize(numBlocks[0] * cellsPerBlock[0],
                                          numBlocks[1] * cellsPerBlock[1],
                                          numBlocks[2] * cellsPerBlock[2]);

      if (domainSize != newDomainSize)
      {
         domainSize = newDomainSize;
         WALBERLA_LOG_WARNING_ON_ROOT("WARNING: Domain size changed due to the chosen domain decomposition.")
      }

      SetupBlockForest sforest;
      sforest.addWorkloadMemorySUIDAssignmentFunction(blockforest::uniformWorkloadAndMemoryAssignment);
      sforest.init(AABB(0_r, 0_r, 0_r,
                        real_c(domainSize[0]), real_c(domainSize[1]), real_c(domainSize[2])),
                   numBlocks[0], numBlocks[1], numBlocks[2],
                   periodicity[0], periodicity[1], periodicity[2]);

      const memory_t memoryLimit = numeric_cast<memory_t>(sforest.getNumberOfBlocks());
      const blockforest::GlobalLoadBalancing::MetisConfiguration<SetupBlock> metisConfig(
         true, false,
         std::bind(blockforest::cellWeightedCommunicationCost, std::placeholders::_1, std::placeholders::_2,
                   cellsPerBlock[0], cellsPerBlock[1], cellsPerBlock[2]));

      sforest.calculateProcessDistribution_Default(uint_c(MPIManager::instance()->numProcesses()),
                                                   memoryLimit,
                                                   "hilbert", 10, false, metisConfig);
      WALBERLA_LOG_INFO_ON_ROOT("SetupBlockForest created successfully:\n" << sforest)
      if (!MPIManager::instance()->rankValid())
         MPIManager::instance()->useWorldComm();

      auto bf = std::make_shared<BlockForest>(uint_c(MPIManager::instance()->rank()), sforest, false);
      blocks = std::make_shared<StructuredBlockForest>(bf, cellsPerBlock[0], cellsPerBlock[1], cellsPerBlock[2]);
      blocks->createCellBoundingBoxes();
   }

   auto allocator = make_shared< gpu::HostFieldAllocator<real_t> >();

   const BlockDataID velocityFieldCpuID =
      field::addToStorage<VelocityField_T>(blocks, "velocity", real_c(0.0), field::fzyx, uint_c(1), allocator);

   const BlockDataID meanVelocityFieldCpuID =
      field::addToStorage<VelocityField_T>(blocks, "mean velocity", real_c(0.0), field::fzyx, uint_c(1), allocator);

   const BlockDataID densityFieldCpuID =
      field::addToStorage<ScalarField_T>(blocks, "density", real_c(1.0), field::fzyx, uint_c(1), allocator);

   const BlockDataID sosFieldCpuID =
      field::addToStorage<TensorField_T>(blocks, "sum of squares", real_c(0.0), field::fzyx, uint_c(1), allocator);

   const BlockDataID flagFieldID = field::addFlagFieldToStorage<FlagField_T>(blocks, "flag field");

   const StorageSpecification_T storageSpec = StorageSpecification_T();
   const BlockDataID pdfFieldCpuID =
      lbm_generated::addPdfFieldToStorage(blocks, "pdfs", storageSpec, uint_c(1), field::fzyx);

   const BlockDataID omegaFieldCpuID =
      field::addToStorage<ScalarField_T>(blocks, "omega", simulationParameters.omega, field::fzyx, uint_c(1), allocator);

   HorizontalMeanVelocityCalculator<VelocityField_T> horizontalMeanCalculator(
      blocks, velocityFieldCpuID, simulationParameters);

   const real_t initialForceFlow = -simulationParameters.coriolisParameterLB * simulationParameters.geostrophicVelocityRemLB;
   const real_t initialForceRem  =  simulationParameters.coriolisParameterLB * simulationParameters.geostrophicVelocityFlowLB;

   setVelocityFieldsGeostrophicPerturbed<VelocityField_T>(
      blocks,
      velocityFieldCpuID,
      meanVelocityFieldCpuID,
      simulationParameters.geostrophicVelocityFlowLB,
      simulationParameters.geostrophicVelocityRemLB,
      simulationParameters.initializerPerturbationAmplitude,
      simulationParameters.channelHalfWidth,
      simulationParameters.wallAxis,
      simulationParameters.flowAxis);

   const FlagUID fluidFlagUID("Fluid");

   Config::Block boundaryBlock;
   boundaries::createBoundaryConfig(simulationParameters, boundaryBlock);

   geometry::initBoundaryHandling<FlagField_T>(*blocks, flagFieldID, Config::BlockHandle(&boundaryBlock));
   geometry::setNonBoundaryCellsToDomain<FlagField_T>(*blocks, flagFieldID, fluidFlagUID);

   if (simulationParameters.obstacleType != "none")
   {
      const auto & dom = simulationParameters.domainSize;
      const uint_t flowAxis = simulationParameters.flowAxis;
      const uint_t wallAxis = simulationParameters.wallAxis;
      const uint_t remAxis  = 3 - wallAxis - flowAxis;

      Vector3<real_t> center(0_r, 0_r, 0_r);
      center[flowAxis] = real_c(dom[flowAxis]) * simulationParameters.objCenterFlowRel;
      center[wallAxis] = real_c(dom[wallAxis]) * simulationParameters.objCenterWallRel;
      center[remAxis]  = real_c(dom[remAxis])  * simulationParameters.objCenterRemRel;

      if (simulationParameters.obstacleType == "cube" && simulationParameters.cubeOnGround)
      {
         const real_t hy = real_c(simulationParameters.cubeHalfY);
         if (hy > real_t(0))
            center[wallAxis] = hy + real_t(0.5);
      }

      const FlagUID obstacleUID("Obstacle");
      const FlagUID noSlipUID("NoSlip");

      uint64_t localObstacleCells = 0;

      for (auto blockIt = blocks->begin(); blockIt != blocks->end(); ++blockIt)
      {
         auto * flagField = blockIt->getData<FlagField_T>(flagFieldID);
         WALBERLA_CHECK_NOT_NULLPTR(flagField);

         const auto obstacleFlag = flagField->registerFlag(obstacleUID);
         const auto noSlipFlag   = flagField->registerFlag(noSlipUID);
         const auto fluidFlag    = flagField->getFlag(FlagUID("Fluid"));

         const auto ci = flagField->xyzSize();
         for (auto cellIt = ci.begin(); cellIt != ci.end(); ++cellIt)
         {
            Cell g(*cellIt);
            blocks->transformBlockLocalToGlobalCell(g, *blockIt);

            Vector3<real_t> p;
            blocks->getCellCenter(p, g);

            bool inside = false;

            if (simulationParameters.obstacleType == "cylinder")
            {
               const real_t R = real_c(simulationParameters.cylRadius);
               if (R > real_t(0))
               {
                  const real_t dx = p[flowAxis] - center[flowAxis];
                  const real_t dy = p[wallAxis] - center[wallAxis];
                  inside = (dx * dx + dy * dy <= R * R);
               }
            }
            else if (simulationParameters.obstacleType == "cube")
            {
               const real_t hx = real_c(simulationParameters.cubeHalfX);
               const real_t hy = real_c(simulationParameters.cubeHalfY);
               const real_t hz = real_c(simulationParameters.cubeHalfZ);

               if (hx > real_t(0) && hy > real_t(0) && hz > real_t(0))
               {
                  inside =
                     std::fabs(p[flowAxis] - center[flowAxis]) <= hx &&
                     std::fabs(p[wallAxis] - center[wallAxis]) <= hy &&
                     std::fabs(p[remAxis]  - center[remAxis])  <= hz;
               }
            }

            if (inside)
            {
               flagField->addFlag(*cellIt, obstacleFlag);
               flagField->addFlag(*cellIt, noSlipFlag);
               flagField->removeFlag(*cellIt, fluidFlag);
               ++localObstacleCells;
            }
         }
      }

      uint64_t globalObstacleCells = localObstacleCells;
      mpi::allReduceInplace(globalObstacleCells, mpi::SUM);

      WALBERLA_LOG_INFO_ON_ROOT(
         "Obstacle type=" << simulationParameters.obstacleType
         << " cylRadius=" << simulationParameters.cylRadius
         << " cubeHalf=(" << simulationParameters.cubeHalfX << "," << simulationParameters.cubeHalfY << "," << simulationParameters.cubeHalfZ << ")"
         << " centerRel=(" << simulationParameters.objCenterFlowRel << "," << simulationParameters.objCenterWallRel << "," << simulationParameters.objCenterRemRel << ")"
         << " cube_on_ground=" << (simulationParameters.cubeOnGround ? "true" : "false")
         << " obstacleCells=" << globalObstacleCells);
   }
   else
   {
      WALBERLA_LOG_INFO_ON_ROOT("No obstacle requested; skipping obstacle flagging.");
   }

   const BlockDataID pdfFieldGpuID =
      lbm_generated::addGPUPdfFieldToStorage<PdfFieldCpu_T>(blocks, pdfFieldCpuID, storageSpec, "pdfs on GPU", true);

   const BlockDataID velocityFieldGpuID =
      gpu::addGPUFieldToStorage<VelocityField_T>(blocks, velocityFieldCpuID, "velocity on GPU", true);

   const BlockDataID densityFieldGpuID =
      gpu::addGPUFieldToStorage<ScalarField_T>(blocks, densityFieldCpuID, "density on GPU", true);

   const BlockDataID meanVelocityFieldGpuID =
      gpu::addGPUFieldToStorage<VelocityField_T>(blocks, meanVelocityFieldCpuID, "mean velocity on GPU", true);

   const BlockDataID sosFieldGpuID =
      gpu::addGPUFieldToStorage<TensorField_T>(blocks, sosFieldCpuID, "sum of squares on GPU", true);

   const BlockDataID omegaFieldGpuID =
      gpu::addGPUFieldToStorage<ScalarField_T>(blocks, omegaFieldCpuID, "omega on GPU", true);

   const Cell innerOuterSplit = Cell(1, 1, 1);
   Vector3<int32_t> gpuBlockSize(128, 1, 1);

   SweepCollection_T sweepCollection(
      blocks,
      omegaFieldGpuID,
      pdfFieldGpuID,
      velocityFieldGpuID,
      densityFieldGpuID,
      initialForceFlow,
      initialForceRem,
      gpuBlockSize[0],
      gpuBlockSize[1],
      gpuBlockSize[2],
      simulationParameters.omega,
      innerOuterSplit
   );

   for (auto & block : *blocks)
      sweepCollection.initialise(&block);

   SetterGPU_T gpuSetter(
      pdfFieldGpuID,
      velocityFieldGpuID,
      initialForceFlow,
      initialForceRem,
      gpuBlockSize[0],
      gpuBlockSize[1],
      gpuBlockSize[2],
      simulationParameters.density
   );

   for (auto & block : *blocks)
      gpuSetter(&block);

   WelfordSweepGPU_T welfordSweep(
      meanVelocityFieldGpuID,
      sosFieldGpuID,
      velocityFieldGpuID,
      0.0,
      gpuBlockSize[0],
      gpuBlockSize[1],
      gpuBlockSize[2]
   );

   BoundaryCollection_T boundaryCollection(blocks, flagFieldID, pdfFieldGpuID, fluidFlagUID);

   std::unique_ptr<WFB_bottom_T> wfb_bottom_ptr;
   std::unique_ptr<WFB_top_T> wfb_top_ptr;

#if defined FILTERED_VELOCITY
   wfb_bottom_ptr = std::make_unique<WFB_bottom_T>(
   blocks,
   pdfFieldGpuID,
   velocityFieldGpuID,
   simulationParameters.velocityFilterWidth,
   simulationParameters.samplingShift,
   simulationParameters.z0LB,
   velocityFieldCpuID
);

   wfb_top_ptr = std::make_unique<WFB_top_T>(
      blocks,
      pdfFieldGpuID,
      velocityFieldGpuID,
      simulationParameters.velocityFilterWidth,
      simulationParameters.z0LB,
      simulationParameters.samplingShift,
      velocityFieldCpuID
   );
#else
   wfb_bottom_ptr = std::make_unique<WFB_bottom_T>(
      blocks,
      pdfFieldGpuID,
      velocityFieldGpuID,
      simulationParameters.z0LB,
      velocityFieldCpuID
   );

   wfb_top_ptr = std::make_unique<WFB_top_T>(
      blocks,
      pdfFieldGpuID,
      velocityFieldGpuID,
      simulationParameters.z0LB,
      velocityFieldCpuID
   );
#endif

   NoSlipGPU_T noSlip(blocks, pdfFieldGpuID);
   FreeSlipTopGPU_T freeSlipTop(blocks, pdfFieldGpuID);

   if (simulationParameters.boundaryCondition == "NoSlip" || simulationParameters.obstacleType != "none")
   {
      noSlip.fillFromFlagField<FlagField_T>(blocks, flagFieldID, FlagUID("NoSlip"), fluidFlagUID);
   }

   if (!simulationParameters.fullChannel)
   {
      freeSlipTop.fillFromFlagField<FlagField_T>(blocks, flagFieldID, FlagUID("FreeSlip"), fluidFlagUID);
   }

   if (simulationParameters.boundaryCondition == "WFB")
   {
      wfb_bottom_ptr->fillFromFlagField<FlagField_T>(blocks, flagFieldID, FlagUID("WFB_bottom"), fluidFlagUID);

      if (simulationParameters.fullChannel)
      {
         wfb_top_ptr->fillFromFlagField<FlagField_T>(blocks, flagFieldID, FlagUID("WFB_top"), fluidFlagUID);
      }
   }

   const bool cudaEnabledMPI = channelParameter.getParameter<bool>("cudaEnabledMPI", false);
   UniformGPUScheme<Stencil_T> communication(blocks, cudaEnabledMPI);
   auto packInfo = std::make_shared< lbm_generated::UniformGeneratedGPUPdfPackInfo<PdfFieldGpu_T> >(pdfFieldGpuID);
   communication.addPackInfo(packInfo);

   SweepTimeloop timeloop(blocks->getBlockStorage(), simulationParameters.timesteps);

   int streamHighPriority = 0;
   int streamLowPriority = 0;
   WALBERLA_GPU_CHECK(gpuDeviceGetStreamPriorityRange(&streamLowPriority, &streamHighPriority))
   auto defaultStream = gpu::StreamRAII::newPriorityStream(streamLowPriority);
   sweepCollection.setOuterPriority(streamHighPriority);

   auto wfbLambda = [&wfb_bottom_ptr, &wfb_top_ptr, &simulationParameters](IBlock * block)
   {
      (*wfb_bottom_ptr)(block);
      if (simulationParameters.fullChannel)
         (*wfb_top_ptr)(block);
   };

   auto noSlipLambda = [&noSlip](IBlock * block)
   {
      noSlip(block);
   };

   auto freeSlipLambda = [&freeSlipTop](IBlock * block)
   {
      freeSlipTop(block);
   };

   auto macroscopicLambda = [&sweepCollection](IBlock * block)
   {
      sweepCollection.calculateMacroscopicParameters(block);
   };

   auto doWelfordSample = [&]() -> bool
   {
      const uint_t ts = timeloop.getCurrentTimeStep();

      if (ts < simulationParameters.samplingStart)
         return false;

      if (simulationParameters.samplingInterval == 0)
         return true;

      return ((ts - simulationParameters.samplingStart) % simulationParameters.samplingInterval) == 0;
   };

   auto welfordPrep = [&]()
   {
      const uint_t ts = timeloop.getCurrentTimeStep();

      if (ts == simulationParameters.samplingStart)
      {
         welfordSweep.setCounter(0.0);

         for (auto & block : *blocks)
         {
            auto * meanField = block.template getData<VelocityField_T>(meanVelocityFieldCpuID);
            auto * sosField  = block.template getData<TensorField_T>(sosFieldCpuID);

            WALBERLA_CHECK_NOT_NULLPTR(meanField)
            WALBERLA_CHECK_NOT_NULLPTR(sosField)

            meanField->setWithGhostLayer(0.0);
            sosField->setWithGhostLayer(0.0);
         }

         gpu::fieldCpy< gpu::GPUField< VelocityField_T::value_type >, VelocityField_T >(
            blocks, meanVelocityFieldGpuID, meanVelocityFieldCpuID);

         gpu::fieldCpy< gpu::GPUField< TensorField_T::value_type >, TensorField_T >(
            blocks, sosFieldGpuID, sosFieldCpuID);
      }

      if (doWelfordSample())
      {
         welfordSweep.setCounter(welfordSweep.getCounter() + 1.0);
      }
   };

   auto welfordLambda = [&](IBlock * block)
   {
      if (doWelfordSample())
         welfordSweep(block, defaultStream);
   };

   auto coriolisForceUpdate = [&]()
   {
      const uint_t ts = timeloop.getCurrentTimeStep();

      if (ts % 100 != 0 && ts != 0)
         return;

      WALBERLA_GPU_CHECK(gpuDeviceSynchronize());

      gpu::fieldCpy< VelocityField_T, gpu::GPUField< VelocityField_T::value_type > >(
         blocks, velocityFieldCpuID, velocityFieldGpuID);

      horizontalMeanCalculator.calculate();

      const real_t uMean = horizontalMeanCalculator.meanFlow();
      const real_t wMean = horizontalMeanCalculator.meanRem();

      const real_t f  = simulationParameters.coriolisParameterLB;
      const real_t Ug = simulationParameters.geostrophicVelocityFlowLB;
      const real_t Vg = simulationParameters.geostrophicVelocityRemLB;

      const real_t F_flow = -f * (Vg - wMean);
      const real_t F_rem  =  f * (Ug - uMean);

      sweepCollection.setF_flow(F_flow);
      sweepCollection.setF_rem(F_rem);

      WALBERLA_LOG_INFO_ON_ROOT(
         "Coriolis update at ts=" << ts
         << " | uMean=" << uMean
         << " | wMean=" << wMean
         << " | Ug_LB=" << Ug
         << " | Vg_LB=" << Vg
         << " | f_LB=" << f
         << " | F_flow=" << F_flow
         << " | F_rem=" << F_rem
         << " | applied_F_flow=" << sweepCollection.getF_flow()
         << " | applied_F_rem=" << sweepCollection.getF_rem()
      );
   };

   timeloop.add()
      << BeforeFunction(communication.getStartCommunicateFunctor(), "Start Communication")
      << Sweep(freeSlipLambda, "FreeSlip");

   timeloop.add()
      << Sweep(noSlipLambda, "NoSlip");

   timeloop.add()
      << Sweep(wfbLambda, "WFB");

   timeloop.add()
      << Sweep(sweepCollection.streamCollide(SweepCollection_T::INNER, defaultStream),
               "StreamCollide inner");

   timeloop.add()
      << BeforeFunction(communication.getWaitFunctor(), "Wait Communication")
      << Sweep(sweepCollection.streamCollide(SweepCollection_T::OUTER, defaultStream),
               "StreamCollide outer");

   timeloop.add()
      << Sweep(macroscopicLambda, "Macroscopic")
      << BeforeFunction(coriolisForceUpdate, "Coriolis Force Update");

   timeloop.add()
      << BeforeFunction(welfordPrep, "Welford Prep")
      << Sweep(welfordLambda, "Welford");

   if (simulationParameters.vtkFrequency > 0)
   {
      auto vtkWriter = vtk::createVTKOutput_BlockData(
         *blocks,
         "field_writer",
         simulationParameters.vtkFrequency,
         0,
         false,
         "vtk_out",
         "simulation_step",
         false,
         false,
         true,
         false
      );

      vtkWriter->setInitialWriteCallsToSkip(simulationParameters.vtkStart);
      auto velWriter = make_shared< field::VTKWriter< VelocityField_T > >(velocityFieldCpuID, "velocity");
      vtkWriter->addCellDataWriter(velWriter);

      auto sosWriter = make_shared< field::VTKWriter< TensorField_T > >(sosFieldCpuID, "sum_of_squares");
      vtkWriter->addCellDataWriter(sosWriter);

      vtkWriter->addBeforeFunction([&]() {
         WALBERLA_GPU_CHECK(gpuDeviceSynchronize());

         gpu::fieldCpy< VelocityField_T, gpu::GPUField< VelocityField_T::value_type > >(
            blocks, velocityFieldCpuID, velocityFieldGpuID);

         gpu::fieldCpy< TensorField_T, gpu::GPUField< TensorField_T::value_type > >(
            blocks, sosFieldCpuID, sosFieldGpuID);
      });

      timeloop.addFuncAfterTimeStep(vtk::writeFiles(vtkWriter), "VTK output");
   }

   timeloop.addFuncAfterTimeStep(
      timing::RemainingTimeLogger(timeloop.getNrOfTimeSteps(), 5_r),
      "remaining time logger");

   WALBERLA_LOG_INFO_ON_ROOT("Running GPU timeloop with "
      << timeloop.getNrOfTimeSteps() - 1 << " timesteps...");

   WcTimingPool timing;
   WcTimer timer;

   WALBERLA_GPU_CHECK(gpuDeviceSynchronize());
   timer.start();
   timeloop.run(timing);
   WALBERLA_GPU_CHECK(gpuDeviceSynchronize());

   gpu::fieldCpy< TensorField_T, gpu::GPUField< TensorField_T::value_type > >(
      blocks, sosFieldCpuID, sosFieldGpuID);

   gpu::fieldCpy< VelocityField_T, gpu::GPUField< VelocityField_T::value_type > >(
      blocks, meanVelocityFieldCpuID, meanVelocityFieldGpuID);

   WALBERLA_GPU_CHECK(gpuDeviceSynchronize());

   timer.end();

   double time = timer.max();
   walberla::mpi::reduceInplace(time, walberla::mpi::MAX);

   const auto timeloopTiming = timing.getReduced();
   WALBERLA_LOG_INFO_ON_ROOT("Timeloop timing:\n" << *timeloopTiming);

   lbm_generated::PerformanceEvaluation<FlagField_T> performance(blocks, flagFieldID, fluidFlagUID);
   performance.logResultOnRoot(simulationParameters.timesteps, time);

   for (auto & block : *blocks)
   {
      auto * sosField = block.getData<TensorField_T>(sosFieldCpuID);
      WALBERLA_CHECK_NOT_NULLPTR(sosField);
   }

   return EXIT_SUCCESS;
}

} // namespace walberla

int main(int argc, char** argv)
{
   return walberla::main(argc, argv);
}
